# -*- coding: utf-8 -*-
"""
V 形磁鐵軌道（磁力加速器）理論模型與數值模擬
=================================================
模型：
  1. 每顆磁鐵以「多點磁偶極」近似（方形磁鐵切 2x2x2、環形磁輪切成同心圓環上的點）。
  2. 磁輪（左右兩個環形磁鐵 + 輪軸）與 16 顆軌道磁鐵之間的總磁位能 U(x) 由偶極-偶極
     交互作用加總而得；磁力 F_x = -dU/dx。
  3. 磁輪滾動不滑動：等效質量 m_eff = m + I/R^2；另含滾動摩擦 mu_r * m * g。
  4. 由 U(x) 的最高點（不穩定平衡點）微擾釋放，數值積分運動方程，
     讀出距離軌道末端 50 mm 處（光電閘位置）的瞬時速度。
座標：x 沿運動方向（由寬口往窄口），y 為橫向（輪軸方向），z 為鉛直方向。
單位：SI。
"""
import numpy as np
from dataclasses import dataclass, replace
from scipy.integrate import solve_ivp

MU0 = 4e-7 * np.pi
G = 9.81


@dataclass
class Params:
    # ---- 軌道幾何（實驗變因） ----
    angle_deg: float = 10.0      # 軌道夾角（兩排磁鐵之間的全角）
    spacing: float = 0.030       # 同一排相鄰磁鐵「中心」距 [m]（= 邊緣空隙 + 15 mm；用 layout() 由實驗定義換算）
    width0: float = 0.085        # 起點處兩排磁鐵「中心」的橫向距離 [m]（= 內側邊緣距 W + 15 mm）
    n_pairs: int = 4             # 軌道上的磁鐵對位置數（實驗一、三、四放 4 對；實驗二的軌道有 8 個位置）
    present: tuple = None        # 哪幾對磁鐵存在（None = 全部），用於實驗二
    gate_offset: float = 0.050   # 光電閘距最後一對磁鐵的距離 [m]（組員確認：最後一對磁鐵後 50 mm）
    gate_ref: int = None         # 光電閘參考的磁鐵對編號；None = 實際存在的最後一對（敏感度分析可改為固定）
    wheel_antiparallel: bool = False   # 兩磁輪磁矩反平行（同時把下排極性翻轉，使同側仍相斥、對側由吸引變相斥）
    # ---- 磁鐵 ----
    Br_track: float = 1.20       # 軌道方形磁鐵剩磁 [T]（N35 約 1.17~1.21 T）
    cube: tuple = (0.015, 0.015, 0.010)   # 方形磁鐵 長、寬、高 [m]
    Br_wheel: float = 1.20       # 磁輪環形磁鐵剩磁 [T]
    R_out: float = 0.020         # 磁輪外半徑 [m]
    R_in: float = 0.003          # 磁輪內半徑 [m]
    t_wheel: float = 0.010       # 磁輪厚度 [m]（未量測，假設值）
    rho: float = 7500.0          # 釹鐵硼密度 [kg/m^3]
    m_axle: float = 0.005        # 輪軸質量 [kg]
    axle_len: float = 0.220      # 輪軸長 [m]
    # ---- 耗散 ----
    mu_r: float = 0.010          # 等效滾動摩擦係數（擬合參數）
    k_mag: float = 1.0           # 磁耦合修正係數（擬合參數，吸收退磁/鋼板/尺寸不確定）
    # ---- 磁化方向與數值設定 ----
    track_axis: str = "y"        # 軌道磁鐵磁化軸："y"（水平、朝向磁輪）或 "z"（鉛直、沿厚度）
    n_sub: int = 2               # 方形磁鐵每邊切分數（收斂測試用）
    wheel_grid: tuple = (3, 16, 2)  # 磁輪切分（半徑圈數、角度數、厚度層數）

    # ---------- 推導量 ----------
    @property
    def wheel_y(self):           # 磁輪中心離軌道中線的橫向距離
        return self.axle_len / 2 - self.t_wheel / 2

    @property
    def m_wheel_each(self):
        return self.rho * np.pi * (self.R_out**2 - self.R_in**2) * self.t_wheel

    @property
    def mass(self):
        return 2 * self.m_wheel_each + self.m_axle

    @property
    def m_eff(self):             # 滾動等效質量 m + I/R^2
        I = 2 * 0.5 * self.m_wheel_each * (self.R_out**2 + self.R_in**2)
        return self.mass + I / self.R_out**2

    @property
    def track_len(self):
        return (self.n_pairs - 1) * self.spacing


PLATE_LEN = 0.350                # 430 不鏽鋼板長度 [m]


def gate_x(p):
    """光電閘位置：最後一對磁鐵中心後方 gate_offset。"""
    present = range(p.n_pairs) if p.present is None else p.present
    ref = max(present) if p.gate_ref is None else p.gate_ref
    return ref * p.spacing + p.gate_offset


def layout(p, angle=None, gap_mm=None, W_cm=None, n_total=None):
    """以實驗量測的定義建立幾何：
         gap_mm —— 同排相鄰磁鐵「邊緣之間的空隙」（組員確認；與原報告示意圖一致）
         W_cm   —— 起點處兩排磁鐵「內側邊緣」之間的距離（軌道寬度；組員確認）
       換算成模型使用的中心距：spacing = gap + 磁鐵邊長，width0 = W + 磁鐵寬。
       若兩排在末端會重疊（中心距 < 磁鐵寬），自動減少每排磁鐵數（實際能擺下的對數）。
       回傳的 Params 帶有 n_requested 以便判斷是否被截短。"""
    q = p
    if angle is not None:
        q = replace(q, angle_deg=float(angle))
    if gap_mm is not None:
        q = replace(q, spacing=gap_mm / 1000 + q.cube[0])
    if W_cm is not None:
        q = replace(q, width0=W_cm / 100 + q.cube[1])
    n = (n_total // 2) if n_total is not None else q.n_pairs
    req = n
    t = np.tan(np.radians(q.angle_deg / 2))
    while n > 1 and q.width0 - 2 * (n - 1) * q.spacing * t < q.cube[1] - 1e-9:
        n -= 1
    q = replace(q, n_pairs=n)
    q.n_requested = req
    return q


def feasible(q):
    """兩排末端不重疊。實驗四 7.5 cm（外緣 105 mm）與實驗三 35 mm（排長 365 mm）都已略超出
    350×100 mm 鋼板，可見磁鐵可略微超出板緣，故鋼板尺寸不列為硬限制。"""
    req = getattr(q, "n_requested", q.n_pairs)
    return q.n_pairs == req


# ---------------------------------------------------------------- 幾何離散化
def _cube_points(p):
    a, b, h = p.cube
    V = a * b * h
    m = p.Br_track / MU0 * V
    n = p.n_sub
    g = (np.arange(n) + 0.5) / n - 0.5
    o = np.array([[gx * a, gy * b, gz * h] for gx in g for gy in g for gz in g])
    return o, np.full(len(o), m / len(o))


def _wheel_points(p):
    nr, nth, nt = p.wheel_grid
    pts, w = [], []
    edges = np.linspace(p.R_in, p.R_out, nr + 1)
    for i in range(nr):
        r0, r1 = edges[i], edges[i + 1]
        r = 0.5 * (r0 + r1)
        area = np.pi * (r1**2 - r0**2) / nth
        for th in np.linspace(0, 2 * np.pi, nth, endpoint=False):
            for k in range(nt):
                dy = (k + 0.5) / nt * p.t_wheel - p.t_wheel / 2
                pts.append([r * np.cos(th), dy, r * np.sin(th)])
                w.append(area * p.t_wheel / nt)
    pts = np.array(pts)
    m = p.Br_wheel / MU0 * np.array(w)
    return pts, m


def track_magnets(p):
    """回傳軌道磁鐵中心 (x, y, z) 與磁矩方向（沿 y，同極朝外對著磁輪 → 斥力）。"""
    half = np.tan(np.radians(p.angle_deg / 2))
    idx = range(p.n_pairs) if p.present is None else p.present
    C, D = [], []
    for i in idx:
        x = i * p.spacing
        w = p.width0 / 2 - x * half
        for s in (+1, -1):
            C.append([x, s * w, p.cube[2] / 2])
            if p.track_axis == "z":
                D.append([0, 0, -1.0 if p.wheel_antiparallel else -float(s)])  # 鉛直磁化：與同側磁輪相斥
            else:
                D.append([0, -1.0, 0])      # 水平磁化：磁矩指向 -y，與兩個 +y 磁輪同極相對
    return np.array(C), np.array(D)


def potential(p, xs, dz=0.0):
    """磁輪位於 x 處時的總磁位能 U(x)（向量化）。dz：磁輪整體上移量（用於求鉛直分力）。"""
    xs = np.atleast_1d(xs)
    co, cm = _cube_points(p)
    wo, wm = _wheel_points(p)
    C, D = track_magnets(p)
    # 軌道源點
    src = (C[:, None, :] + co[None, :, :]).reshape(-1, 3)
    msrc = (D[:, None, :] * cm[None, :, None]).reshape(-1, 3)
    U = np.zeros_like(xs, dtype=float)
    zc = p.R_out + dz                             # 磁輪中心高度（磁輪在桌面上滾動）
    for sgn in (+1, -1):                          # 左右兩個磁輪，磁矩皆指向 +y
        base = np.array([0.0, sgn * p.wheel_y, zc])
        wp = wo + base
        mw = np.zeros((len(wm), 3)); mw[:, 1] = wm * (sgn if p.wheel_antiparallel else 1)
        for j, x in enumerate(xs):
            P = wp + np.array([x, 0, 0])
            r = P[:, None, :] - src[None, :, :]
            rn = np.linalg.norm(r, axis=2)
            rh = r / rn[..., None]
            m1m2 = mw @ msrc.T
            a = np.einsum('ik,ijk->ij', mw, rh)
            b = np.einsum('jk,ijk->ij', msrc, rh)
            U[j] += np.sum(MU0 / (4 * np.pi) * (m1m2 - 3 * a * b) / rn**3)
    return p.k_mag * U


def simulate(p, nx=400, return_traj=False):
    """回傳光電閘速度 [m/s]。"""
    present = range(p.n_pairs) if p.present is None else p.present
    x_first = min(present) * p.spacing
    x_last = max(present) * p.spacing
    x_gate = gate_x(p)                                       # 最後一對磁鐵後 50 mm
    xs = np.linspace(x_first - 0.08, x_gate + 0.02, nx)
    U = potential(p, xs)
    F = -np.gradient(U, xs)
    # 從位能最高點（只在磁鐵區附近找）稍微往前釋放
    mask = (xs >= x_first - 0.04) & (xs <= x_last)
    i0 = np.where(mask)[0][np.argmax(U[mask])]
    fr = p.mu_r * p.mass * G
    # 峰值處 F≈0 小於滾動摩擦，磁輪不會自行啟動；取峰值下游第一個 F > 2·摩擦力 的位置釋放
    j = i0 + 1
    while j < len(xs) - 1 and F[j] <= 2 * fr:
        j += 1
    x0 = xs[j]

    def rhs(t, y):
        x, v = y
        f = np.interp(x, xs, F) - fr * np.sign(v if abs(v) > 1e-6 else 1)
        return [v, f / p.m_eff]

    ev = lambda t, y: y[0] - x_gate
    ev.terminal, ev.direction = True, 1
    stop = lambda t, y: y[1] + 1e-4 if t > 0.05 else 1
    stop.terminal = True
    sol = solve_ivp(rhs, (0, 5), [x0, 0.0], events=[ev, stop], max_step=1e-3, rtol=1e-8)
    v_gate = sol.y[1, -1] if sol.t_events[0].size else 0.0
    if return_traj:
        return v_gate, sol, xs, U, F, x0, x_gate
    return v_gate


def energy_estimate(p, nx=400):
    """能量法：v = sqrt(2 (U_max - U_gate - f*d) / m_eff)。"""
    present = range(p.n_pairs) if p.present is None else p.present
    x_first, x_last = min(present) * p.spacing, max(present) * p.spacing
    x_gate = gate_x(p)
    xs = np.linspace(x_first - 0.04, x_last, nx // 2)
    U = potential(p, xs)
    i = np.argmax(U)
    Ug = potential(p, [x_gate])[0]
    E = U[i] - Ug - p.mu_r * p.mass * G * (x_gate - xs[i])
    return np.sqrt(max(E, 0) * 2 / p.m_eff)
