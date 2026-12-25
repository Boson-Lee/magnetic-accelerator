# -*- coding: utf-8 -*-
"""
計算全部模擬與理論結果（不繪圖）。
輸出：
  ../圖表/模擬結果.json          —— 擬合參數與統計量
  ../圖表/source_data/*.csv       —— 每張圖的來源數據
繪圖請接著執行 figures.py。
"""
import json, os, csv
import numpy as np
from dataclasses import replace
from model import Params, potential, simulate, track_magnets, G, layout, feasible, gate_x
from theory import v_line
from data import *

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "圖表")
SRC = os.path.join(OUT, "source_data")
os.makedirs(SRC, exist_ok=True)

# 主模型：軌道磁鐵沿厚度（鉛直）磁化，磁力用名目剩磁 1.2 T（k = 1），唯一擬合參數為滾動摩擦係數 μ_r。依實驗影片，實驗一、三、四都只在起點端放 4 對（8 顆）；
# 基準 10°、邊緣空隙 15 mm（中心距 30 mm）、內側寬 7.0 cm（中心距 85 mm）。
BASE = layout(Params(mu_r=0.002, track_axis="z"), angle=10, gap_mm=15, W_cm=7.0, n_total=8)
BASE2 = replace(BASE, n_pairs=8)         # 實驗二：同一軌道畫滿 8 對位置；「放起點 8 顆」即基準配置


def configs(b1=None):
    """b1：基準配置（4 對）；實驗二使用同一幾何、8 個位置。"""
    b1 = BASE if b1 is None else b1
    b2 = replace(b1, n_pairs=8)
    rows = []
    for a, v in zip(*EXP1_ANGLE):
        rows.append(("exp1", a, v, layout(b1, angle=a, n_total=8), None))
    s2 = b2.spacing
    for n, v in zip(*EXP2_START):
        k = n // 2
        rows.append(("exp2s", n, v, replace(b2, present=tuple(range(k))), [(0, (k - 1) * s2)]))
    for n, v in zip(*EXP2_END):
        k = n // 2
        rows.append(("exp2e", n, v, replace(b2, present=tuple(range(8 - k, 8))), [((8 - k) * s2, 7 * s2)]))
    for s, v in zip(*EXP3_SPACING):
        rows.append(("exp3", s, v, layout(b1, gap_mm=s, n_total=8), None))
    for w, v in zip(*EXP4_WIDTH):
        rows.append(("exp4", w, v, layout(b1, W_cm=w, n_total=8), None))
    return rows


def energy_terms(p):
    """回傳 (ΔU, 行進距離)；ΔU 為 k=1 時位能最高點與光電閘處的位能差。"""
    present = range(p.n_pairs) if p.present is None else p.present
    xf, xl = min(present) * p.spacing, max(present) * p.spacing
    xg = gate_x(p)
    xs = np.linspace(xf - 0.04, xl, 160)
    U = potential(replace(p, k_mag=1.0), xs)
    i = np.argmax(U)
    return U[i] - potential(replace(p, k_mag=1.0), [xg])[0], xg - xs[i]


def fit_k(a, b, v):
    """v² = k·a − b 的最小平方解（對照模型：固定摩擦、擬合磁力縮放 k）。"""
    return float(np.sum(a * (v**2 + b)) / np.sum(a * a))


def fit_mu(a, b1, v):
    """主模型：磁力用名目剩磁（k = 1），v² = a − μ_r·b1，b1 = 2mgℓ/m_eff，以最小平方擬合 μ_r。"""
    return float(np.sum(b1 * (a - v**2)) / np.sum(b1 * b1))


def v_from(mu, e, d, p):
    """k = 1、滾動摩擦係數 mu 時的終點速度 [cm/s]。"""
    return np.sqrt(max(e * 2 / p.m_eff - 2 * mu * p.mass * G * d / p.m_eff, 0)) * 100


def write_csv(name, header, rows):
    with open(os.path.join(SRC, name), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def main():
    rows = configs()
    v_exp = np.array([r[2] for r in rows]) / 100
    # ---------- 主模型（數值模擬）：磁力用名目剩磁，擬合滾動摩擦係數 μ_r ----------
    E = np.array([energy_terms(r[3]) for r in rows])
    a = 2 * E[:, 0] / BASE.m_eff
    b1 = 2 * BASE.mass * G * E[:, 1] / BASE.m_eff
    mu_sim = fit_mu(a, b1, v_exp)
    v_sim = np.sqrt(np.clip(a - mu_sim * b1, 0, None))
    # ---------- 理論模型（連續偶極線）：同樣擬合 μ_r ----------
    UL = np.array([v_line(replace(r[3], mu_r=0.0), r[4]) ** 2 * BASE.m_eff / 2 for r in rows])
    a2 = 2 * UL / BASE.m_eff
    mu_th = fit_mu(a2, b1, v_exp)
    v_th = np.sqrt(np.clip(a2 - mu_th * b1, 0, None))
    # ---------- 對照：水平磁化（同樣只擬合 μ_r） ----------
    Ey = np.array([energy_terms(replace(r[3], track_axis="y")) for r in rows])
    ay = 2 * Ey[:, 0] / BASE.m_eff; by = 2 * BASE.mass * G * Ey[:, 1] / BASE.m_eff
    mu_y = fit_mu(ay, by, v_exp)
    v_y = np.sqrt(np.clip(ay - mu_y * by, 0, None))
    # ---------- 基準配置：直接積分運動方程 ----------
    p_chk = replace(BASE, k_mag=1.0, mu_r=mu_sim)
    v_ode, sol, xs, U, F, x0, xg = simulate(p_chk, return_traj=True)

    res = {"mu_sim": mu_sim, "mu_th": mu_th, "k_sim": 1.0, "track_axis": BASE.track_axis,
           "mass": BASE.mass, "m_eff": BASE.m_eff, "v_ode_baseline": v_ode,
           "v_energy_baseline": float(v_sim[0]), "x_release_mm": x0 * 1000, "x_gate_mm": xg * 1000,
           "U_max_mJ": float(U.max() * 1000), "F_max_mN": float(F.max() * 1000),
           "wheel_y_mm": BASE.wheel_y * 1000, "rows": []}
    res["mu_y"] = mu_y
    res["rms_y"] = float(np.sqrt(np.mean((v_y - v_exp) ** 2)) * 100)
    for r, ve, vs, vt, vy in zip(rows, v_exp, v_sim, v_th, v_y):
        res["rows"].append({"exp": r[0], "x": r[1], "v_exp": ve * 100, "v_sim": vs * 100, "v_th": vt * 100,
                            "v_sim_y": vy * 100, "n_pairs": r[3].n_pairs,
                            "pitch_mm": r[3].spacing * 1000, "width_center_mm": r[3].width0 * 1000})
    res["rms_sim"] = float(np.sqrt(np.mean((v_sim - v_exp) ** 2)) * 100)
    res["rms_th"] = float(np.sqrt(np.mean((v_th - v_exp) ** 2)) * 100)
    write_csv("fig3_experiment_vs_models.csv",
              ["experiment", "variable", "v_exp_cm_s", "v_theory_cm_s", "v_sim_cm_s", "v_sim_horizontal_cm_s"],
              [[q["exp"], q["x"], round(q["v_exp"], 2), round(q["v_th"], 3), round(q["v_sim"], 3), round(q["v_sim_y"], 3)]
               for q in res["rows"]])

    # ---------- 圖1、圖2 來源數據 ----------
    C, _ = track_magnets(p_chk)
    write_csv("fig1_track_geometry.csv", ["x_mm", "y_mm"], [[round(c[0] * 1000, 3), round(c[1] * 1000, 3)] for c in C])
    write_csv("fig2_potential_force.csv", ["x_mm", "U_mJ", "Fx_mN"],
              [[round(x * 1000, 3), U[i] * 1000, F[i] * 1000] for i, x in enumerate(xs)])
    write_csv("fig2_trajectory.csv", ["t_s", "x_mm", "v_cm_s"],
              [[sol.t[i], sol.y[0, i] * 1000, sol.y[1, i] * 100] for i in sorted(set(range(0, len(sol.t), max(1, len(sol.t) // 400))) | {len(sol.t) - 1})])

    # ---------- 圖4：標度律 ----------
    s_, v_ = np.array(EXP3_SPACING[0], float), np.array(EXP3_SPACING[1])
    slope, icpt = np.polyfit(np.log(s_), np.log(v_), 1)                  # 對邊緣空隙（原始量測量）
    pitch = s_ + BASE.cube[0] * 1000
    pslope, picpt = np.polyfit(np.log(pitch), np.log(v_), 1)              # 對中心距（理論 v ∝ 中心距^(-1/2)）
    vm3 = np.array([q["v_sim"] for q in res["rows"] if q["exp"] == "exp3"])
    mslope = np.polyfit(np.log(pitch), np.log(vm3), 1)[0]
    W, vw = np.array(EXP4_WIDTH[0]), np.array(EXP4_WIDTH[1])
    # 鉛直磁化下 v ∝ d0^(-3/2)，故以 v^(-2/3) 對 W 作線性檢驗
    m1, b1 = np.polyfit(W, vw ** (-2 / 3), 1)
    vm4 = np.array([q["v_sim"] for q in res["rows"] if q["exp"] == "exp4"])
    mm, bm = np.polyfit(W, vm4 ** (-2 / 3), 1)
    # W 為內側邊緣距；中心半寬 = (W + 15 mm)/2，故 v^(-2/3) 歸零處對應 D_eff = (W0 + 15 mm)/2
    c = BASE.cube[1] * 1000
    res.update({"spacing_exponent": float(slope), "spacing_intercept": float(icpt),
                "pitch_exponent": float(pslope), "pitch_intercept": float(picpt), "pitch_exponent_model": float(mslope),
                "width_fit": [float(m1), float(b1)], "D_eff_mm": float((-b1 / m1 * 10 + c) / 2),
                "D_eff_model_mm": float((-bm / mm * 10 + c) / 2),
                "width_lin_r": float(np.corrcoef(W, vw ** (-2 / 3))[0, 1])})

    # ---------- 圖5：實驗二位能剖面 ----------
    xx = np.linspace(-0.04, 7 * BASE2.spacing + 0.10, 340)
    prof = {}
    for key, pres in [("all16", None), ("start8", tuple(range(4))), ("end8", tuple(range(4, 8)))]:
        prof[key] = potential(replace(BASE2, present=pres, k_mag=1.0), xx) * 1000
    write_csv("fig5_exp2_potential_profiles.csv", ["x_mm", "U_all16_mJ", "U_start8_mJ", "U_end8_mJ"],
              [[round(x * 1000, 3), prof["all16"][i], prof["start8"][i], prof["end8"][i]] for i, x in enumerate(xx)])
    res["exp2_gate_mm"] = {key: gate_x(replace(BASE2, present=pres)) * 1000
                           for key, pres in [("all16", None), ("start8", tuple(range(4))), ("end8", tuple(range(4, 8)))]}

    # ---------- 圖6：設計參數掃描 ----------
    angs = [5, 10, 15, 20, 25, 30]
    widths = [4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0]   # 內側邊緣距（8.0 cm 時外緣 110 mm，略超出鋼板）
    Qa = [[layout(BASE, angle=an, W_cm=w, n_total=8) for w in widths] for an in angs]
    Z = [[v_from(mu_sim, *energy_terms(q), BASE) for q in row] for row in Qa]
    Fa = [[feasible(q) for q in row] for row in Qa]
    sps = [5, 10, 15, 20, 25, 30, 35]
    Ns = list(range(4, 25, 2))                               # 每次增減一對磁鐵
    Qb = [[layout(BASE, gap_mm=s, n_total=n) for n in Ns] for s in sps]
    Z2 = [[v_from(mu_sim, *energy_terms(q), BASE) for q in row] for row in Qb]
    Fb = [[feasible(q) for q in row] for row in Qb]
    res["scan_angle_width"] = {"angles": angs, "widths": widths, "v": np.round(Z, 3).tolist(), "feasible": Fa}
    res["scan_spacing_N"] = {"spacings": sps, "N": Ns, "v": np.round(Z2, 3).tolist(), "feasible": Fb}
    write_csv("fig6a_scan_angle_width.csv", ["angle_deg"] + [f"W={w}cm" for w in widths],
              [[an] + [round(z, 3) if ok else "" for z, ok in zip(row, frow)] for an, row, frow in zip(angs, Z, Fa)])
    write_csv("fig6b_scan_spacing_N.csv", ["spacing_mm"] + [f"N={n}" for n in Ns],
              [[s] + [round(z, 3) if ok else "" for z, ok in zip(row, frow)] for s, row, frow in zip(sps, Z2, Fb)])
    # 圖4a：無摩擦（μ_r = 0）模型的間距曲線
    res["exp3_frictionless"] = [float(v_from(0.0, *E[i], BASE)) for i, r in enumerate(rows) if r[0] == "exp3"]
    res["x_peak_mm"] = float(xs[np.argmax(U)] * 1000)

    with open(os.path.join(OUT, "模擬結果.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "scan_angle_width", "scan_spacing_N")},
                     default=float, indent=1))


if __name__ == "__main__":
    main()
