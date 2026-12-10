# -*- coding: utf-8 -*-
"""
能量起點的檢驗（報告 2.3、4.5 節）：
比較能量法以「位能最高點」與以「釋放點」（磁力首次達到 mult 倍摩擦力處）為起點的擬合結果。
只印出結果，不寫檔。
"""
import numpy as np
from dataclasses import replace
from scipy.optimize import minimize_scalar
from model import potential, gate_x, G
from run_all import configs, BASE

rows = configs()
v = np.array([r[2] for r in rows]) / 100
M, MG = BASE.m_eff, BASE.mass * G

PROFILE = []                                        # 每個條件的 (x, U, F, 最高點索引)，k = 1
for r in rows:
    p = r[3]
    present = range(p.n_pairs) if p.present is None else p.present
    xf, xl = min(present) * p.spacing, max(present) * p.spacing
    xs = np.linspace(xf - 0.04, gate_x(p), 700)
    U = potential(replace(p, k_mag=1.0), xs)
    PROFILE.append((xs, U, -np.gradient(U, xs), int(np.argmax(U[xs <= xl]))))


def speeds(mu, k=1.0, mult=None):
    """終點速度 [m/s]。mult=None：以最高點為起點；否則以磁力首次超過 mult·μ_r·mg 處為起點。無法啟動時回傳 None。"""
    out = []
    for xs, U, F, i in PROFILE:
        x0, u0 = xs[i], U[i]
        if mult is not None:
            hit = np.where(k * F[i + 1:] > mult * mu * MG)[0]
            if not hit.size:
                return None
            j = i + 1 + hit[0]
            t = (mult * mu * MG / k - F[j - 1]) / (F[j] - F[j - 1])
            x0, u0 = xs[j - 1] + t * (xs[j] - xs[j - 1]), U[j - 1] + t * (U[j] - U[j - 1])
        out.append(2 * (k * (u0 - U[-1]) - mu * MG * (xs[-1] - x0)) / M)
    return np.sqrt(np.clip(out, 0, None))


def loss(mu, k, mult):
    s = speeds(mu, k, mult)
    return 1e9 if s is None else float(np.sum((s**2 - v**2) ** 2))


def report(label, mu, k, s):
    g = [n for n, r in enumerate(rows) if r[0] == "exp2s"]
    g3 = [n for n, r in enumerate(rows) if r[0] == "exp3"]
    print(f"{label}: k={k:.2f} mu_r={mu:.4f} RMSE={np.sqrt(np.mean((s - v)**2))*100:.2f} cm/s "
          f"放起點 {100*(s[g[-1]]-s[g[0]]):+.1f} 間距 {100*(s[g3[-1]]-s[g3[0]]):+.1f}")


if __name__ == "__main__":
    base = None
    for label, m in (("最高點", None), ("磁力=1倍摩擦", 1.0), ("磁力=2倍摩擦", 2.0)):
        mu = minimize_scalar(lambda q: loss(q, 1.0, m), bounds=(0.001, 0.05), method="bounded").x
        s = speeds(mu, 1.0, m)
        base = s if base is None else base
        report("主模型（k=1）" + label, mu, 1.0, s)
        print(f"    與最高點擬合的最大差異 {np.abs(s - base).max()*100:.2f} cm/s")
    for label, m in (("最高點", None), ("磁力=1倍摩擦", 1.0), ("磁力=2倍摩擦", 2.0)):
        best = min(((loss(mu, k, m), k, mu) for k in np.arange(1.10, 1.60, 0.01) for mu in np.arange(0.015, 0.055, 0.0005)))
        report("同時擬合 k 與 mu_r，" + label, best[2], best[1], speeds(best[2], best[1], m))
    d = np.abs(speeds(0.035, 1.35) - speeds(0.035, 1.35, 2.0)) * 100
    print(f"k=1.35、mu_r=0.035：最高點與 2 倍摩擦起點最大差 {d.max():.1f} cm/s，於", [(rows[n][0], rows[n][1]) for n in np.where(d > d.max() - 0.01)[0]])
    xs, U, F, i = PROFILE[0]
    mu = 0.0136
    j = i + 1 + np.where(F[i + 1:] > 2 * mu * MG)[0][0]
    print(f"基準配置 最高點到釋放點：{(xs[j]-xs[i])*1000:.1f} mm，位能降 {(U[i]-U[j])*1000:.2f} mJ，摩擦 {mu*MG*(xs[j]-xs[i])*1000:.2f} mJ")
