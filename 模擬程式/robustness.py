# -*- coding: utf-8 -*-
"""
審稿第三輪要求的穩健性分析（輸出 ../圖表/穩健性分析.json 與 source_data/fig7_*.csv）：
  1. 基準配置只計一次、完全排除時的 μ_r、RMSE、R² 與間距斜率
  2. 以獨立條件為單位的 bootstrap（基準與 16 顆只算一次）
  3. 留一組交叉驗證（四組擬合 μ_r，預測第五組）
  4. 磁力強度 k 與 μ_r 的退化谷：每個 k 重新擬合 μ_r，記錄 RMSE 與放起點變化量
  5. 各組最小平方斜率（含與不含基準點），比較實驗與模型
  6. 寬度律：直接擬合冪次
  7. 圖6b 的最佳磁鐵數在 k = 0.81、1、1.21、1.35 下的變化
  8. 兩個模型在相同 μ_r 下的差異
  9. 幾何與極性敏感度
 10. 只計 19 個獨立條件時的最佳 k 與粗略 F 檢驗範圍（報告 4.5、5.2 節）
 11. 實驗二三種配置的能量收支，以及只用放起點 8 與 16 顆反解 (k, μ_r)（報告 4.4 節）
 12. 子偶極加密、不重新擬合（報告表5）
"""
import json, os, csv
import numpy as np
from dataclasses import replace
from scipy import stats
from run_all import configs, energy_terms, BASE, G, v_line, layout
from model import feasible

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "圖表")
SRC = os.path.join(OUT, "source_data")
GROUPS = ["exp1", "exp2s", "exp2e", "exp3", "exp4"]
rng = np.random.default_rng(1)


def vmod(E, mu, k=1.0, p=BASE):
    return np.sqrt(np.clip(2 * (k * E[:, 0] - mu * p.mass * G * E[:, 1]) / p.m_eff, 0, None)) * 100


def fitmu(E, v, k=1.0, w=None, p=BASE):
    a = 2 * k * E[:, 0] / p.m_eff; b = 2 * p.mass * G * E[:, 1] / p.m_eff
    w = np.ones(len(v)) if w is None else w
    return float(np.sum(w * b * (a - (v / 100) ** 2)) / np.sum(w * b * b))


def stats_of(vm, v, idx=None):
    idx = np.arange(len(v)) if idx is None else np.asarray(idx)
    r = np.sqrt(np.mean((vm[idx] - v[idx]) ** 2)); c = np.std(v[idx])
    return {"rmse": float(r), "rmse_const": float(c), "R2": float(1 - r**2 / c**2)}


def main():
    rows = configs()
    v = np.array([r[2] for r in rows])
    E = np.array([energy_terms(r[3]) for r in rows])
    gid = np.array([r[0] for r in rows])
    base_idx = [i for i, r in enumerate(rows) if (r[0], r[1]) in {("exp1", 10), ("exp2s", 8), ("exp3", 15), ("exp4", 7.0)}]
    dup16 = [i for i, r in enumerate(rows) if (r[0], r[1]) == ("exp2e", 16)]
    once = [i for i in range(len(rows)) if i not in base_idx[1:] and i not in dup16]     # 19 個獨立條件
    nobase = [i for i in range(len(rows)) if i not in base_idx and i not in dup16]     # 排除基準，18 筆
    res = {}
    mu_all = fitmu(E, v)
    for name, idx in (("all23", list(range(len(rows)))), ("base_once19", once), ("no_base18", nobase)):
        m = fitmu(E[idx], v[idx])
        vm = vmod(E, m)
        d = {g: float(vm[gid == g][-1] - vm[gid == g][0]) for g in GROUPS}
        res[name] = {"mu": m, **stats_of(vm, v, idx), "delta_exp2s": d["exp2s"], "base_residual": float(vm[base_idx[0]] - v[base_idx[0]])}
    # 間距斜率：含與不含 15 mm
    p = np.log(np.array([15, 20, 25, 30, 35]) + 15.0); y = np.log(v[gid == "exp3"])
    for name, sl in (("with_base", slice(0, 5)), ("without_base", slice(1, 5))):
        lr = stats.linregress(p[sl], y[sl]); t = stats.t.ppf(0.975, len(p[sl]) - 2)
        res[f"spacing_slope_{name}"] = [float(lr.slope), float(lr.slope - t * lr.stderr), float(lr.slope + t * lr.stderr)]
    vm_main = vmod(E, mu_all)
    lrm = stats.linregress(p[1:], np.log(vm_main[gid == "exp3"][1:]))
    res["spacing_slope_model_without_base"] = float(lrm.slope)

    # 2. 以獨立條件為單位的 bootstrap
    boot = []
    for _ in range(2000):
        idx = rng.choice(once, len(once))
        boot.append(fitmu(E[idx], v[idx]))
    res["mu_boot_conditions"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]

    # 3. 留一組交叉驗證（每組自己的 16 顆／基準重複保留在該組內）
    cv = {}
    for g in GROUPS:
        tr = [i for i in once if gid[i] != g]
        m = fitmu(E[tr], v[tr]); vm = vmod(E, m)
        te = np.where(gid == g)[0]
        cv[g] = {"mu_train": m, "rmse_pred": float(np.sqrt(np.mean((vm[te] - v[te]) ** 2))),
                 "rmse_group_mean": float(np.std(v[te])), "delta_pred": float(vm[te][-1] - vm[te][0]),
                 "delta_exp": float(v[te][-1] - v[te][0])}
    res["leave_one_group_out"] = cv

    # 4. k–μ 退化谷
    ks = np.round(np.arange(0.70, 1.61, 0.05), 3)
    valley = []
    for k in ks:
        m = fitmu(E, v, k); vm = vmod(E, m, k)
        valley.append([float(k), m, float(np.sqrt(np.mean((vm - v) ** 2))), float(vm[gid == "exp2s"][-1] - vm[gid == "exp2s"][0])])
    res["k_mu_valley"] = valley
    with open(os.path.join(SRC, "fig7_k_mu_valley.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["k", "mu_r_fit", "rmse_cm_s", "delta_start_group_cm_s"]); w.writerows(valley)

    # 5. 各組最小平方斜率（實驗 vs 模型），含與不含基準點
    xs = {g: np.array([r[1] for r in rows if r[0] == g], float) for g in GROUPS}
    slopes = {}
    for g in GROUPS:
        te = np.where(gid == g)[0]
        for tag, keep in (("all", np.ones(len(te), bool)), ("no_base", ~np.isin(te, base_idx))):
            if keep.sum() < 2:
                continue
            se = np.polyfit(xs[g][keep], v[te][keep], 1)[0]; sm = np.polyfit(xs[g][keep], vm_main[te][keep], 1)[0]
            slopes[f"{g}_{tag}"] = {"exp": float(se), "model": float(sm), "ratio": float(sm / se)}
    res["group_slopes"] = slopes

    # 6. 寬度律冪次
    W = xs["exp4"]; vw = v[gid == "exp4"]
    d0 = 105 - (W * 10 + 15) / 2            # mm
    lr = stats.linregress(np.log(d0), np.log(vw)); t = stats.t.ppf(0.975, 3)
    res["width_power_fit"] = [float(-lr.slope), float(-lr.slope - t * lr.stderr), float(-lr.slope + t * lr.stderr)]
    res["width_r_by_power"] = {str(pw): float(np.corrcoef(W, vw ** pw)[0, 1]) for pw in (1, -2 / 3, -1, -2)}

    # 7. 最佳磁鐵數的穩健性
    sps = [5, 10, 15, 20, 25, 30, 35]; Ns = list(range(4, 25, 2))
    Qb = [[layout(BASE, gap_mm=s, n_total=n) for n in Ns] for s in sps]
    Eb = [[energy_terms(q) for q in row] for row in Qb]
    Fb = [[feasible(q) for q in row] for row in Qb]
    best = {}
    for k in (0.81, 1.0, 1.21, 1.35):
        m = fitmu(E, v, k)
        bk = {}
        for s, row, frow in zip(sps, Eb, Fb):
            vals = [vmod(np.array([e]), m, k)[0] if ok else -np.inf for e, ok in zip(row, frow)]
            bk[s] = Ns[int(np.argmax(vals))]
        best[str(k)] = {"mu": m, "best_N": bk}
    res["optimal_N_vs_k"] = best
    flat = {}                                           # k = 1 時的最佳磁鐵數，以及與它相差 0.3 cm/s 以內的數量（報告 5.7 節）
    for s, row, frow in zip(sps, Eb, Fb):
        vals = {n: float(vmod(np.array([e]), mu_all)[0]) for n, e, ok in zip(Ns, row, frow) if ok}
        top = max(vals.values())
        flat[s] = {"best_N": max(vals, key=vals.get), "v_best": top, "N_within_0.3": [n for n, x in vals.items() if top - x <= 0.3]}
    res["optimal_N_flatness"] = flat

    # 8. 兩個模型在相同 μ_r 下的差異
    UL = np.array([v_line(replace(r[3], mu_r=0.0), r[4]) ** 2 * BASE.m_eff / 2 for r in rows])
    EL = np.c_[UL, E[:, 1]]
    for mu in (0.0, mu_all):
        dv = vmod(EL, mu) - vmod(E, mu)
        res[f"theory_minus_sim_mu{mu:.3f}"] = {"max_abs": float(np.max(np.abs(dv))), "mean": float(np.mean(dv)),
                                               "dU_ratio_mean": float(np.mean(UL / E[:, 0]))}

    # 9. 幾何與極性敏感度（重新擬合 μ_r）
    sens = {}
    for name, fn in (("D_minus5mm", lambda q: replace(q, axle_len=q.axle_len - 0.010)),
                     ("D_plus5mm", lambda q: replace(q, axle_len=q.axle_len + 0.010)),
                     ("wheels_antiparallel", lambda q: replace(q, wheel_antiparallel=True))):
        Ex = np.array([energy_terms(fn(r[3])) for r in rows])
        m = fitmu(Ex, v); vm = vmod(Ex, m)
        sens[name] = {"mu": m, "rmse": float(np.sqrt(np.mean((vm - v) ** 2))),
                      "delta": {g: float(vm[gid == g][-1] - vm[gid == g][0]) for g in GROUPS}}
    res["geometry_polarity_sensitivity"] = sens

    # 10. 只計 19 個獨立條件：每個 k 重新擬合 μ_r，F(1, n−2) 的粗略 95% 範圍
    kf = np.arange(0.60, 1.80, 0.002)
    ms = np.array([fitmu(E[once], v[once], k) for k in kf])
    sse = np.array([np.sum((vmod(E[once], m, k) - v[once]) ** 2) for m, k in zip(ms, kf)])
    j, dof = int(sse.argmin()), len(once) - 2
    inside = kf[sse <= sse[j] * (1 + stats.f.ppf(0.95, 1, dof) / dof)]
    res["k_profile_19_conditions"] = {"k_best": float(kf[j]), "mu": float(ms[j]), "rmse": float(np.sqrt(sse[j] / len(once))),
                                      "k_range_F95": [float(inside[0]), float(inside[-1])]}

    # 11. 能量收支（位能最高點至各自光電閘）與兩點反解
    MG = BASE.mass * G
    KE = 0.5 * BASE.m_eff * (v / 100) ** 2
    at = {name: next(i for i, r in enumerate(rows) if (r[0], r[1]) == key)
          for name, key in (("start8", ("exp2s", 8)), ("all16", ("exp2s", 16)), ("end8", ("exp2e", 8)))}
    res["energy_budget"] = {n: {"dU_mJ": float(E[i, 0] * 1e3), "path_cm": float(E[i, 1] * 100),
                                "friction_mJ": float(mu_all * MG * E[i, 1] * 1e3),
                                "net_mJ": float((E[i, 0] - mu_all * MG * E[i, 1]) * 1e3), "KE_exp_mJ": float(KE[i] * 1e3)}
                            for n, i in at.items()}
    two = [at["start8"], at["all16"]]
    k2, m2 = np.linalg.solve(np.c_[E[two, 0], -MG * E[two, 1]], KE[two])
    d3 = vmod(E, m2, k2)[gid == "exp3"]
    res["two_point_solution"] = {"k": float(k2), "mu": float(m2), "delta_exp3": float(d3[-1] - d3[0])}

    # 12. 子偶極加密（μ_r 固定為主模型值）
    vr = vmod(np.array([energy_terms(replace(r[3], n_sub=3, wheel_grid=(5, 24, 3))) for r in rows]), mu_all)
    res["refined_dipoles"] = {"rmse": float(np.sqrt(np.mean((vr - v) ** 2))),
                              "delta_exp2s": float(vr[gid == "exp2s"][-1] - vr[gid == "exp2s"][0]),
                              "max_abs_change": float(np.max(np.abs(vr - vm_main)))}

    with open(os.path.join(OUT, "穩健性分析.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
