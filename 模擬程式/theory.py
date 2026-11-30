# -*- coding: utf-8 -*-
"""
理論模型：連續磁偶極線（line-dipole）近似
------------------------------------------
把每一排磁鐵視為線密度 1/s 的連續磁偶極線，磁輪視為單一磁偶極（磁矩沿輪軸 y）。
磁偶極-磁偶極位能（磁矩反平行、皆垂直於磁鐵排）：
    u(ξ, η) = (μ0 m_w m_t / 4π) · ( -1/r^3 + 3η^2/r^5 ),  r^2 = ξ^2 + η^2
平行磁鐵排（η = d 固定）可得解析積分：
    ∫ u dξ = (μ0 m_w m_t / 4π) · ξ(ξ^2 + 2d^2) / (d^2 (ξ^2+d^2)^{3/2})
無限長一排： U∞ = μ0 m_w m_t / (2π s d^2)
半無限長一排（磁輪位於排頭）： U = μ0 m_w m_t / (4π s d^2)
V 形軌道則數值計算一維積分。
"""
import numpy as np
from scipy.integrate import quad
from model import Params, MU0, G, gate_x


def moments(p):
    m_t = p.Br_track / MU0 * np.prod(p.cube)
    m_w = p.Br_wheel / MU0 * np.pi * (p.R_out**2 - p.R_in**2) * p.t_wheel
    return m_w, m_t


def G_parallel(xi, d):
    """平行排的解析不定積分（無因次部分）"""
    return xi * (xi**2 + 2 * d**2) / (d**2 * (xi**2 + d**2) ** 1.5)


def U_line(p, x, segments=None):
    """磁輪位於 x 時，兩排（連續化）磁鐵對兩個磁輪的總位能。"""
    m_w, m_t = moments(p)
    C = MU0 * m_w * m_t / (4 * np.pi) / p.spacing
    ta = np.tan(np.radians(p.angle_deg / 2))
    if segments is None:
        segments = [(0.0, (p.n_pairs - 1) * p.spacing)]
    tot = 0.0
    for (a, b) in segments:
        # 連續化：每顆磁鐵代表 [x_i - s/2, x_i + s/2]
        a -= p.spacing / 2; b += p.spacing / 2
        zeta = p.R_out - p.cube[2] / 2                   # 磁輪中心與磁鐵中心的高度差
        def f(xp):
            eta = p.wheel_y - (p.width0 / 2 - xp * ta)   # 磁輪到同側磁鐵排的橫向距離
            eta2 = p.wheel_y + (p.width0 / 2 - xp * ta)  # 對側磁鐵排
            xi = x - xp
            if p.track_axis == "z":
                # 鉛直磁化：u ∝ 3ηζ/r⁵（同側相斥），對側磁輪為 −3η'ζ/r'⁵（相吸）
                r2 = xi**2 + eta**2 + zeta**2
                r2b = xi**2 + eta2**2 + zeta**2
                return 3 * eta * zeta / r2**2.5 - 3 * eta2 * zeta / r2b**2.5
            r2 = xi**2 + eta**2
            near = (-1 / r2**1.5 + 3 * eta**2 / r2**2.5)
            r2b = xi**2 + eta2**2
            far = (-1 / r2b**1.5 + 3 * eta2**2 / r2b**2.5)
            return near + far
        tot += quad(f, a, b, limit=200)[0]
    return 2 * C * tot      # 左右兩個磁輪


def v_line(p, segments=None, k=1.0):
    """能量法：自位能最高點釋放 → 光電閘速度。"""
    if segments is None:
        segments = [(0.0, (p.n_pairs - 1) * p.spacing)]
    x_lo = segments[0][0] - 0.04
    x_hi = segments[-1][1]
    xs = np.linspace(x_lo, x_hi, 120)
    U = np.array([U_line(p, x, segments) for x in xs])
    i = np.argmax(U)
    x_gate = gate_x(p)
    dE = k * (U[i] - U_line(p, x_gate, segments)) - p.mu_r * p.mass * G * (x_gate - xs[i])
    return np.sqrt(max(dE, 0) * 2 / p.m_eff)
