from itertools import combinations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="VSEPR 分子模型模擬器", layout="wide")

# 側邊欄控制參數（對應原本 Colab 表單）
st.sidebar.header("分子參數")
m = st.sidebar.slider("鍵結電子域 (bonding pair) : m", min_value=0, max_value=6, value=3, step=1)
n = st.sidebar.slider("孤對電子域 (lone pair) : n", min_value=0, max_value=4, value=1, step=1)
w = st.sidebar.slider("孤對電子斥力權數 : w", min_value=1.0, max_value=2.0, value=2.0, step=0.005)

st.sidebar.header("視覺微調")
scale = st.sidebar.slider("鍵結長度比例", min_value=0.4, max_value=1.2, value=0.85, step=0.05)
lp_dist = st.sidebar.slider("孤對電子距離", min_value=0.1, max_value=0.5, value=0.26, step=0.02)
lp_split = st.sidebar.slider("孤對雙點間距", min_value=0.02, max_value=0.15, value=0.075, step=0.005)

p = 4
N = 5000
alpha = 0.1


# 將球面角度 θ、φ 轉換成三維座標（半徑固定為 1）
def xyz(q):
    theta, phi = q.T
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    return np.column_stack([x, y, z])


# 計算總排斥能量 E 及三維座標的負梯度 g
def calc(u, W, p):
    E, g = 0.0, np.zeros_like(u)
    for i, j in combinations(range(len(u)), 2):
        d = u[i] - u[j]  # 兩電子域之間的位移向量
        r = max(np.linalg.norm(d), 1e-9)  # 兩電子域之間的距離
        E += W[i] * W[j] / r**p
        f = p * W[i] * W[j] * d / r ** (p + 2)  # 負梯度
        g[i] += f
        g[j] -= f
    return E, g


# 利用鏈鎖律將三維負梯度 g 換成兩個球面角度的負梯度
def angle_gradient(q, g):
    theta, phi = q.T
    d_theta = np.column_stack([
        np.cos(theta) * np.cos(phi),
        np.cos(theta) * np.sin(phi),
        -np.sin(theta),
    ])
    d_phi = np.column_stack([
        -np.sin(theta) * np.sin(phi),
        np.sin(theta) * np.cos(phi),
        np.zeros(len(q)),
    ])
    return np.column_stack([np.sum(g * d_theta, axis=1), np.sum(g * d_phi, axis=1)])


@st.cache_data(show_spinner=False)
def optimize(m, n, w, p, N, alpha):
    W = np.array([1.0] * m + [w] * n)
    u = np.random.default_rng(2026).normal(size=(m + n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)  # 只在初始化時設定單位球面
    q = np.column_stack([
        np.arccos(np.clip(u[:, 2], -1, 1)),
        np.arctan2(u[:, 1], u[:, 0]),
    ])
    E0, _ = calc(xyz(q), W, p)
    cur_alpha = alpha
    # 一般梯度下降：更新角度，不投影三維座標
    for t in range(1, N + 1):
        E, g = calc(xyz(q), W, p)
        h = angle_gradient(q, g)
        if np.linalg.norm(h) < 1e-6:
            break
        v = q + cur_alpha * h  # h 是負梯度，所以往正方向更新
        if calc(xyz(v), W, p)[0] <= E:
            q = v
        else:
            cur_alpha /= 2  # 能量增加時縮小學習率
    u = xyz(q)
    E, g = calc(u, W, p)
    return u, E0, E, g, t, float(np.linalg.norm(angle_gradient(q, g)))


def _perp_unit(v):
    ref = np.array([1.0, 0.0, 0.0]) if abs(v[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    perp = np.cross(v, ref)
    norm = np.linalg.norm(perp)
    return perp / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0])


def _lone_pair_shell(center_lp, direction, r_along=0.13, r_perp=0.095, n_u=12, n_v=8):
    """以 center_lp 為基準，沿 direction 往外微調後建立包覆孤對電子的橢球外殼。"""
    d = direction / np.linalg.norm(direction)
    e1 = _perp_unit(d)
    e2 = np.cross(d, e1)

    center = center_lp + d * (r_along * 0.35)

    u = np.linspace(0, 2 * np.pi, n_u)
    v = np.linspace(0, np.pi, n_v)
    cu, su = np.cos(u), np.sin(u)
    cv, sv = np.cos(v), np.sin(v)

    local_d = r_along * np.outer(np.ones_like(u), cv)
    local_e1 = r_perp * np.outer(cu, sv)
    local_e2 = r_perp * np.outer(su, sv)

    X = center[0] + local_d * d[0] + local_e1 * e1[0] + local_e2 * e2[0]
    Y = center[1] + local_d * d[1] + local_e1 * e1[1] + local_e2 * e2[1]
    Z = center[2] + local_d * d[2] + local_e1 * e1[2] + local_e2 * e2[2]
    return X, Y, Z


def build_figure(m, n, w, p, N, alpha, scale, lp_dist, lp_split):
    u, _, _, _, _, _ = optimize(m, n, w, p, N, alpha)

    bond_u = u[:m] * scale
    lp_u = u[m:]

    # 1. 中心原子 + 鍵結原子點
    bond_names = [f"X{i+1}" for i in range(m)]
    pts_xyz = [np.array([0.0, 0.0, 0.0])] + [pt for pt in bond_u]
    pts_label = ["A"] + bond_names
    pts_type = ["中心"] + ["鍵結"] * m

    # 2. 孤對電子：每個方向拆成兩個點，不畫連線
    lp_centers = []
    for i, v in enumerate(lp_u):
        perp = _perp_unit(v)
        center_lp = v * lp_dist
        lp_centers.append(center_lp)
        pts_xyz.append(center_lp + lp_split * perp)
        pts_xyz.append(center_lp - lp_split * perp)
        pts_label.extend([f"E{i+1}a", f"E{i+1}b"])
        pts_type.extend(["孤對", "孤對"])

    points = pd.DataFrame(pts_xyz, columns=["x", "y", "z"])
    points["粒子"] = pts_label
    points["類型"] = pts_type

    # 計算鍵結兩兩夾角與 3D 標籤位置（角平分線內側）
    angle_xyz, angle_text = [], []
    angle_radius = scale * 0.42
    for i, j in combinations(range(m), 2):
        vi, vj = u[i], u[j]
        deg = np.degrees(np.arccos(np.clip(np.dot(vi, vj), -1.0, 1.0)))
        bis = bond_u[i] + bond_u[j]
        norm = np.linalg.norm(bis)
        if norm > 1e-9:
            pos = (bis / norm) * angle_radius
        else:
            pos = _perp_unit(vi) * angle_radius
        angle_xyz.append(pos)
        angle_text.append(f"{deg:.1f}°")

    color_map = {"中心": "red", "鍵結": "royalblue", "孤對": "gold"}
    fig = px.scatter_3d(
        points,
        x="x",
        y="y",
        z="z",
        text="粒子",
        color="類型",
        color_discrete_map=color_map,
    )
    fig.update_traces(textposition="top center", marker_size=7)

    # 只替鍵結電子域畫線，孤對完全不連線
    for x, y, z in bond_u:
        fig.add_scatter3d(
            x=[0, x],
            y=[0, y],
            z=[0, z],
            mode="lines",
            line=dict(color="gray", width=4, dash="solid"),
            showlegend=False,
        )

    # 孤對電子：加上半透明橢球外殼（固定表面色，避免撞色/暗斑）
    lp_shell_colors = ["#FFD54F", "#FFE082", "#FFCA28", "#FFF176"]
    for idx, (v, center_lp) in enumerate(zip(lp_u, lp_centers)):
        shell_color = lp_shell_colors[idx % len(lp_shell_colors)]
        X, Y, Z = _lone_pair_shell(center_lp, v, r_along=0.13, r_perp=0.095, n_u=12, n_v=8)
        fig.add_trace(
            go.Surface(
                x=X,
                y=Y,
                z=Z,
                surfacecolor=np.zeros_like(X),
                colorscale=[[0, shell_color], [1, shell_color]],
                opacity=0.22,
                showscale=False,
                lighting=dict(ambient=0.9, diffuse=0.25, specular=0.1, roughness=0.9),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # 角度文字直接放進 3D 場景，隨模型一起旋轉
    if angle_xyz:
        ax = np.array(angle_xyz)
        fig.add_scatter3d(
            x=ax[:, 0],
            y=ax[:, 1],
            z=ax[:, 2],
            mode="text",
            text=angle_text,
            textfont=dict(size=13, color="#222222"),
            hoverinfo="skip",
            showlegend=False,
        )

    init_camera = dict(
        projection=dict(type="orthographic"),
        center=dict(x=0, y=0, z=0),
        eye=dict(x=1.55, y=1.35, z=1.05),
        up=dict(x=0, y=0, z=1),
    )

    fig.update_layout(
        title="3D 分子幾何",
        height=640,
        dragmode="orbit",
        scene=dict(
            aspectmode="cube",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            camera=init_camera,
        ),
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0.99,
                y=1.06,
                xanchor="right",
                yanchor="top",
                showactive=False,
                buttons=[
                    dict(
                        label="鏡頭置中",
                        method="relayout",
                        args=[{"scene.camera": init_camera}],
                    )
                ],
            )
        ],
        margin=dict(l=0, r=0, t=45, b=0),
    )
    return fig


st.title("3D 分子模型模擬器")

if m + n > 6:
    st.warning("請設定 m + n ≤ 6。")
else:
    fig = build_figure(m, n, w, p, N, alpha, scale, lp_dist, lp_split)
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"scrollZoom": True, "displaylogo": False},
    )
