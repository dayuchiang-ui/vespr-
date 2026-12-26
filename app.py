from itertools import combinations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="VSEPR 分子模型模擬器", layout="wide")

# 已知分子預設模組（依 m + n 由小到大排序）
KNOWN_MOLECULES = sorted(
    [
        {"name": "BF3", "formula": "BF₃", "zh": "三氟化硼", "shape": "平面三角形", "m": 3, "n": 0, "w": 1.000},
        {"name": "H2O", "formula": "H₂O", "zh": "水", "shape": "彎曲形", "m": 2, "n": 2, "w": 1.500},
        {"name": "NH3", "formula": "NH₃", "zh": "氨", "shape": "三角錐形", "m": 3, "n": 1, "w": 1.350},
        {"name": "CH4", "formula": "CH₄", "zh": "甲烷", "shape": "正四面體", "m": 4, "n": 0, "w": 1.000},
        {"name": "ClF3", "formula": "ClF₃", "zh": "三氟化氯", "shape": "T 形", "m": 3, "n": 2, "w": 1.400},
        {"name": "XeF2", "formula": "XeF₂", "zh": "二氟化氙", "shape": "直線形", "m": 2, "n": 3, "w": 1.450},
        {"name": "PCl5", "formula": "PCl₅", "zh": "五氯化磷", "shape": "三角雙錐", "m": 5, "n": 0, "w": 1.000},
        {"name": "BrF5", "formula": "BrF₅", "zh": "五氟化溴", "shape": "四角錐形", "m": 5, "n": 1, "w": 1.300},
        {"name": "XeF4", "formula": "XeF₄", "zh": "四氟化氙", "shape": "平面四邊形", "m": 4, "n": 2, "w": 1.350},
    ],
    key=lambda item: (item["m"] + item["n"], item["name"]),
)
MOLECULE_MAP = {item["name"]: item for item in KNOWN_MOLECULES}
PRESET_NAMES = [item["name"] for item in KNOWN_MOLECULES]
SELECT_OPTIONS = ["請選擇"] + PRESET_NAMES

# 初始化 session_state
if "m" not in st.session_state:
    st.session_state.m = 3
if "n" not in st.session_state:
    st.session_state.n = 1
if "w" not in st.session_state:
    st.session_state.w = 2.0
if "mol_dropdown" not in st.session_state:
    st.session_state.mol_dropdown = "請選擇"
if "pending_preset" not in st.session_state:
    st.session_state.pending_preset = None

# 在建立滑桿前套用下拉式選單選擇的分子預設值，避免 widget 狀態衝突
if st.session_state.pending_preset is not None:
    preset_name = st.session_state.pending_preset
    if preset_name in MOLECULE_MAP:
        preset = MOLECULE_MAP[preset_name]
        st.session_state.m = preset["m"]
        st.session_state.n = preset["n"]
        st.session_state.w = preset["w"]
    st.session_state.pending_preset = None


def on_dropdown_change():
    chosen = st.session_state.mol_dropdown
    if chosen in MOLECULE_MAP:
        st.session_state.pending_preset = chosen


def mark_custom_slider():
    st.session_state.mol_dropdown = "請選擇"


# 側邊欄控制參數
st.sidebar.header("分子參數")
m = st.sidebar.slider(
    "鍵結電子域 (bonding pair) : m",
    min_value=0,
    max_value=6,
    step=1,
    key="m",
    on_change=mark_custom_slider,
)
n = st.sidebar.slider(
    "孤對電子域 (lone pair) : n",
    min_value=0,
    max_value=4,
    step=1,
    key="n",
    on_change=mark_custom_slider,
)
w = st.sidebar.slider(
    "孤對電子斥力權數 : w",
    min_value=1.0,
    max_value=2.0,
    step=0.005,
    key="w",
    on_change=mark_custom_slider,
)

st.sidebar.header("視覺微調")
atom_size = st.sidebar.slider("原子大小（中心／鍵結）", min_value=4, max_value=28, value=12, step=1)
electron_size = st.sidebar.slider("孤對電子大小", min_value=2, max_value=18, value=6, step=1)

# 固定視覺參數（鎖定不開放調整）
SCALE = 0.48
LP_DIST = 0.14
LP_SPLIT = 0.04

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


def _angle_arc_points(vi, vj, radius, steps=18):
    """用球面插值（SLERP）產生兩個單位向量之間的課本式角度弧線。"""
    vi_u = vi / max(np.linalg.norm(vi), 1e-9)
    vj_u = vj / max(np.linalg.norm(vj), 1e-9)
    dot = float(np.clip(np.dot(vi_u, vj_u), -1.0, 1.0))
    omega = np.arccos(dot)
    sin_omega = np.sin(omega)
    if sin_omega < 1e-4:
        return None
    ts = np.linspace(0.0, 1.0, steps)
    weights_i = np.sin((1.0 - ts) * omega) / sin_omega
    weights_j = np.sin(ts * omega) / sin_omega
    arc = (weights_i[:, None] * vi_u[None, :] + weights_j[:, None] * vj_u[None, :])
    arc /= np.linalg.norm(arc, axis=1, keepdims=True)
    return arc * radius


def _lone_pair_shell(center_lp, direction, r_along=0.105, r_perp=0.072, n_u=10, n_v=6):
    """以 center_lp 為正中心建立對稱橢球外殼，避免歪斜。"""
    d = direction / np.linalg.norm(direction)
    e1 = _perp_unit(d)
    e2 = np.cross(d, e1)

    u = np.linspace(0, 2 * np.pi, n_u)
    v = np.linspace(0, np.pi, n_v)
    cu, su = np.cos(u), np.sin(u)
    cv, sv = np.cos(v), np.sin(v)

    local_d = r_along * np.outer(np.ones_like(u), cv)
    local_e1 = r_perp * np.outer(cu, sv)
    local_e2 = r_perp * np.outer(su, sv)

    X = center_lp[0] + local_d * d[0] + local_e1 * e1[0] + local_e2 * e2[0]
    Y = center_lp[1] + local_d * d[1] + local_e1 * e1[1] + local_e2 * e2[1]
    Z = center_lp[2] + local_d * d[2] + local_e1 * e1[2] + local_e2 * e2[2]
    return X, Y, Z


def build_figure(m, n, w, p, N, alpha, atom_size, electron_size):
    u, _, _, _, _, _ = optimize(m, n, w, p, N, alpha)

    bond_u = u[:m] * SCALE
    lp_u = u[m:]

    # 1. 中心原子 + 鍵結原子
    center_xyz = np.array([[0.0, 0.0, 0.0]])
    bond_xyz = bond_u if m > 0 else np.empty((0, 3))
    bond_labels = [f"X{i+1}" for i in range(m)]

    # 2. 孤對電子：每個方向拆成兩個點，不畫連線
    lp_centers = []
    lp_xyz_list = []
    lp_labels = []
    for i, v in enumerate(lp_u):
        perp = _perp_unit(v)
        center_lp = v * LP_DIST
        lp_centers.append(center_lp)
        lp_xyz_list.append(center_lp + LP_SPLIT * perp)
        lp_xyz_list.append(center_lp - LP_SPLIT * perp)
        lp_labels.extend([f"E{i+1}a", f"E{i+1}b"])

    # 計算鍵結兩兩夾角、課本式弧線與 3D 標籤位置
    angle_arcs = []
    angle_xyz, angle_text = [], []
    arc_radius = SCALE * 0.36
    label_radius = SCALE * 0.48
    for i, j in combinations(range(m), 2):
        vi, vj = u[i], u[j]
        deg = np.degrees(np.arccos(np.clip(np.dot(vi, vj), -1.0, 1.0)))
        arc = _angle_arc_points(vi, vj, arc_radius, steps=18)
        if arc is not None:
            angle_arcs.append(arc)
            mid = arc[len(arc) // 2]
            pos = mid / np.linalg.norm(mid) * label_radius
        else:
            bis = bond_u[i] + bond_u[j]
            norm = np.linalg.norm(bis)
            pos = (bis / norm) * label_radius if norm > 1e-9 else _perp_unit(vi) * label_radius
        angle_xyz.append(pos)
        angle_text.append(f"{deg:.1f}°")

    fig = go.Figure()

    # 中心原子 A
    fig.add_trace(
        go.Scatter3d(
            x=center_xyz[:, 0],
            y=center_xyz[:, 1],
            z=center_xyz[:, 2],
            mode="markers+text",
            name="中心",
            text=["A"],
            textposition="top center",
            marker=dict(size=atom_size, color="red"),
        )
    )

    # 鍵結原子 X1..Xm
    if m > 0:
        fig.add_trace(
            go.Scatter3d(
                x=bond_xyz[:, 0],
                y=bond_xyz[:, 1],
                z=bond_xyz[:, 2],
                mode="markers+text",
                name="鍵結",
                text=bond_labels,
                textposition="top center",
                marker=dict(size=atom_size, color="royalblue"),
            )
        )

    # 孤對電子點（不連線）
    if lp_xyz_list:
        lp_xyz = np.array(lp_xyz_list)
        fig.add_trace(
            go.Scatter3d(
                x=lp_xyz[:, 0],
                y=lp_xyz[:, 1],
                z=lp_xyz[:, 2],
                mode="markers+text",
                name="孤對",
                text=lp_labels,
                textposition="top center",
                marker=dict(size=electron_size, color="gold"),
            )
        )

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

    # 計算鍵結兩兩夾角、課本式弧線與 3D 標籤位置
    angle_arcs = []
    angle_xyz, angle_text = [], []
    arc_radius = SCALE * 0.34
    label_radius = SCALE * 0.56
    for i, j in combinations(range(m), 2):
        vi, vj = u[i], u[j]
        deg = np.degrees(np.arccos(np.clip(np.dot(vi, vj), -1.0, 1.0)))

        # 對角線大角（> 135°）在正視角容易穿過中心 A 造成重疊，先不畫弧線
        arc = _angle_arc_points(vi, vj, arc_radius, steps=18) if deg <= 135.0 else None
        if arc is not None:
            angle_arcs.append(arc)
            mid = arc[len(arc) // 2]
            pos = mid / np.linalg.norm(mid) * label_radius
        else:
            bis = bond_u[i] + bond_u[j]
            norm = np.linalg.norm(bis)
            # 反向鍵結角平分線接近 0 時，改放到垂直方向避免疊在 A 上
            pos = (bis / norm) * label_radius if norm > 0.25 else _perp_unit(vi) * label_radius

        # 避免標籤與孤對電子方向重疊
        if len(lp_u) > 0:
            lp_dots = lp_u @ (pos / max(np.linalg.norm(pos), 1e-9))
            if np.max(lp_dots) > 0.82:
                pos = pos * 1.18

        angle_xyz.append(pos)
        angle_text.append(f"{deg:.1f}°")

    # 孤對電子：半透明對稱橢球外殼
    lp_shell_colors = ["#FFD54F", "#FFE082", "#FFCA28", "#FFF176"]
    for idx, (v, center_lp) in enumerate(zip(lp_u, lp_centers)):
        shell_color = lp_shell_colors[idx % len(lp_shell_colors)]
        X, Y, Z = _lone_pair_shell(center_lp, v, r_along=0.105, r_perp=0.072, n_u=10, n_v=6)
        fig.add_trace(
            go.Surface(
                x=X,
                y=Y,
                z=Z,
                surfacecolor=np.zeros_like(X),
                colorscale=[[0, shell_color], [1, shell_color]],
                opacity=0.22,
                showscale=False,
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

    # 正視角且不側傾的置中鏡頭；center.z 調負使分子整體往上挪且轉動不切下緣
    init_camera = dict(
        projection=dict(type="orthographic"),
        center=dict(x=0.0, y=0.0, z=-0.22),
        eye=dict(x=0.0, y=2.5, z=0.0),
        up=dict(x=0.0, y=0.0, z=1.0),
    )

    bound = max(SCALE * 1.65, 0.92)
    fig.update_layout(
        title="3D 分子幾何",
        height=700,
        dragmode="orbit",
        scene=dict(
            aspectmode="cube",
            xaxis=dict(visible=False, range=[-bound, bound]),
            yaxis=dict(visible=False, range=[-bound, bound]),
            zaxis=dict(visible=False, range=[-bound, bound]),
            camera=init_camera,
        ),
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0.01,
                y=0.02,
                xanchor="left",
                yanchor="bottom",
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
        margin=dict(l=0, r=0, t=55, b=60),
    )
    return fig


st.title("3D 分子模型模擬器")

main_col, preset_col = st.columns([3.2, 1.5], gap="medium")

with main_col:
    if m + n > 6:
        st.warning("請設定 m + n ≤ 6。")
    else:
        fig = build_figure(m, n, w, p, N, alpha, atom_size, electron_size)
        st.plotly_chart(
            fig,
            key="vsepr_3d_chart",
            width="stretch",
            config={"scrollZoom": True, "displaylogo": False},
        )

with preset_col:
    st.subheader("已知分子模組")

    def format_option(option: str) -> str:
        if option not in MOLECULE_MAP:
            return option
        item = MOLECULE_MAP[option]
        return f"{item['formula']} {item['zh']}"

    selected_option = st.selectbox(
        "選擇分子",
        options=SELECT_OPTIONS,
        format_func=format_option,
        key="mol_dropdown",
        on_change=on_dropdown_change,
        label_visibility="collapsed",
    )

    if selected_option in MOLECULE_MAP:
        active = MOLECULE_MAP[selected_option]
        st.divider()
        st.markdown(f"**{active['formula']} {active['zh']}**（{active['shape']}）")
        st.markdown(
            f"""
            <div style="display:flex; flex-direction:column; gap:6px; margin-top:8px;">
                <div style="padding:8px 10px; border-radius:8px; background:rgba(128,128,128,0.12);">
                    <span style="opacity:0.75; font-size:0.85rem;">m（鍵結數）</span><br>
                    <strong style="font-size:1.15rem;">{active['m']}</strong>
                </div>
                <div style="padding:8px 10px; border-radius:8px; background:rgba(128,128,128,0.12);">
                    <span style="opacity:0.75; font-size:0.85rem;">n（孤對數）</span><br>
                    <strong style="font-size:1.15rem;">{active['n']}</strong>
                </div>
                <div style="padding:8px 10px; border-radius:8px; background:rgba(128,128,128,0.12);">
                    <span style="opacity:0.75; font-size:0.85rem;">w（斥力權數）</span><br>
                    <strong style="font-size:1.15rem; font-variant-numeric:tabular-nums;">{active['w']:.3f}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )