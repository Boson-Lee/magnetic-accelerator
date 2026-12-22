# -*- coding: utf-8 -*-
"""
補充分析（輸出 ../圖表/審稿補充分析.json）。主模型：磁力用名目剩磁（k = 1），唯一擬合參數為滾動摩擦係數 μ_r。
  1. 擬合品質：常數模型、組平均模型、R²、去除重複條件、μ_r 的 bootstrap 區間、以 v 殘差擬合
  2. 模型比較：主模型、舊模型（固定 μ_r、擬合 k）、k 與 μ_r 皆擬合、再加入磁力下壓、水平磁化
  3. 光電閘固定在 8 對末端的對照
  4. 釋放點敏感度
  5. 推定與未量測參數的敏感度：基準間距、寬度定義、磁輪厚度、剩磁 ±10%
  6. 標度律
  7. 數值收斂
"""
import json, os
import numpy as np
from dataclasses import replace
from scipy.optimize import minimize_scalar, least_squares
from scipy import stats
from model import potential, G, layout, gate_x
from run_all import configs, BASE, BASE2
from data import EXP3_SPACING, EXP4_WIDTH

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "圖表")
rng = np.random.default_rng(0)
GROUPS = ["exp1", "exp2s", "exp2e", "exp3", "exp4"]
H = 1e-4


def terms(p, gate_extra=0.0, release_shift=0.0, downforce=False):
    """回傳 (ΔU, 行進距離[, 下壓力積分])，k = 1。"""
    q = replace(p, k_mag=1.0)
    present = range(q.n_pairs) if q.present is None else q.present
    xf, xl = min(present) * q.spacing, max(present) * q.spacing
    xg = gate_x(q) + gate_extra
    xs = np.linspace(xf - 0.04, xl, 160)
    U = potential(q, xs)
    i = np.argmax(U)
    x0 = xs[i] + release_shift
    U0 = U[i] if release_shift == 0 else potential(q, [x0])[0]
    out = [U0 - potential(q, [xg])[0], xg - x0]
    if downforce:
        xx = np.linspace(x0, xg, 50)
        Fz = -(potential(q, xx, H) - potential(q, xx, -H)) / (2 * H)
        out.append(np.trapezoid(np.clip(-Fz, 0, None), xx))
    return out


def ab(E, p=BASE):
    a = 2 * E[:, 0] / p.m_eff
    b1 = 2 * p.mass * G * E[:, 1] / p.m_eff
    return a, b1


def v_model(E, mu, k=1.0, p=BASE):
    a, b1 = ab(E, p)
    return np.sqrt(np.clip(k * a - mu * b1, 0, None)) * 100


def fit_mu(E, v_exp, p=BASE, k=1.0):
    a, b1 = ab(E, p)
    vv = v_exp / 100
    mu2 = float(np.sum(b1 * (k * a - vv**2)) / np.sum(b1 * b1))
    muv = minimize_scalar(lambda m: np.sum((v_model(E, m, k, p) - v_exp) ** 2), bounds=(0, 0.1), method="bounded").x
    return mu2, float(muv)


def summarize(rows, vm):
    v_exp = np.array([r[2] for r in rows])
    groups = {}
    for g in GROUPS:
        idx = [i for i, r in enumerate(rows) if r[0] == g]
        ve, m = v_exp[idx], vm[idx]
        groups[g] = {"n": len(idx), "rmse_model": float(np.sqrt(np.mean((m - ve) ** 2))),
                     "rmse_group_mean": float(np.std(ve)), "mean_bias": float(np.mean(m - ve)),
                     "delta_exp": float(ve[-1] - ve[0]), "delta_model": float(m[-1] - m[0]),
                     "v_model": m.round(2).tolist()}
    rmse = float(np.sqrt(np.mean((vm - v_exp) ** 2)))
    rmse_const = float(np.std(v_exp))
    dup = [i for i, r in enumerate(rows) if (r[0], r[1]) in {("exp3", 15), ("exp4", 7.0), ("exp2s", 8), ("exp2e", 16)}]
    keep = [i for i in range(len(rows)) if i not in dup]
    return {"rmse": rmse, "rmse_const": rmse_const, "R2": 1 - rmse**2 / rmse_const**2,
            "rmse_dedup": float(np.sqrt(np.mean((vm[keep] - v_exp[keep]) ** 2))),
            "rmse_const_dedup": float(np.std(v_exp[keep])), "n_independent": len(keep), "groups": groups}


def short(s):
    return {"rmse": s["rmse"], "delta": {g: s["groups"][g]["delta_model"] for g in GROUPS},
            "group_rmse": {g: s["groups"][g]["rmse_model"] for g in GROUPS}}


def main():
    rows = configs()
    v_exp = np.array([r[2] for r in rows])
    res = {}
    i16 = [i for i, r in enumerate(rows) if r[0] == "exp2s"][-1]

    # ---------- 1、2：兩種磁化方向 × 數種擬合方式 ----------
    for axis in ("z", "y"):
        E = np.array([terms(replace(r[3], track_axis=axis)) for r in rows])
        a, b1 = ab(E)
        vv = v_exp / 100
        mu2, muv = fit_mu(E, v_exp)
        s = summarize(rows, v_model(E, mu2))
        boot = []
        for _ in range(1000):
            idx = rng.integers(0, len(v_exp), len(v_exp))
            boot.append(fit_mu(E[idx], v_exp[idx])[0])
        s.update({"mu": mu2, "mu_v_space": muv, "rmse_v_space_fit": summarize(rows, v_model(E, muv))["rmse"],
                  "mu_CI95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]})
        res[f"axis_{axis}"] = s
        k_old = float(np.sum(a * (vv**2 + 0.002 * b1)) / np.sum(a * a))
        res[f"axis_{axis}_k_only"] = {"k": k_old, **short(summarize(rows, v_model(E, 0.002, k_old)))}
        (kk, mm), *_ = np.linalg.lstsq(np.c_[a, -b1], vv**2, rcond=None)
        res[f"axis_{axis}_k_mu"] = {"k": float(kk), "mu": float(mm), "Br_eff_T": float(1.2 * np.sqrt(max(kk, 0))),
                                    **short(summarize(rows, v_model(E, mm, kk)))}
        if axis == "z":
            Ez = E

    # 加入磁力下壓：摩擦正向力 = mg + k·F_down
    ED = np.array([terms(r[3], downforce=True) for r in rows])
    a, b1 = ab(ED[:, :2]); d = 2 * ED[:, 2] / BASE.m_eff
    f = lambda x: np.sqrt(np.clip(x[0] * a - x[1] * (b1 + x[0] * d), 0, None)) * 100 - v_exp
    sol = least_squares(f, [1.0, 0.02])
    res["downforce_k_mu"] = {"k": float(sol.x[0]), "mu": float(sol.x[1]), "Br_eff_T": float(1.2 * np.sqrt(sol.x[0])),
                             **short(summarize(rows, f(sol.x) + v_exp))}
    f1 = lambda x: np.sqrt(np.clip(a - x[0] * (b1 + d), 0, None)) * 100 - v_exp
    sol1 = least_squares(f1, [0.01])
    res["downforce_mu_only"] = {"mu": float(sol1.x[0]), **short(summarize(rows, f1(sol1.x) + v_exp))}
    mg = BASE.mass * G
    res["downforce_share"] = {"start8": float(ED[0, 2] / (mg * ED[0, 1])), "all16": float(ED[i16, 2] / (mg * ED[i16, 1])),
                              "path_start8_mm": float(ED[0, 1] * 1000), "path_all16_mm": float(ED[i16, 1] * 1000)}
    share = ED[:, 2] / (mg * ED[:, 1])                          # 各配置沿路徑平均的下壓力／重量（報告 3.4 節）
    res["downforce_share"].update({"min": float(share.min()), "max": float(share.max())})

    mu = res["axis_z"]["mu"]

    # ---------- 3：光電閘固定在 8 對末端後 50 mm ----------
    Eg = np.array([terms(replace(r[3], gate_ref=7)) for r in rows])
    mug = fit_mu(Eg, v_exp)[0]
    res["gate_fixed8"] = {"mu": mug, **short(summarize(rows, v_model(Eg, mug)))}

    # ---------- 4：釋放點敏感度（μ_r 固定為主模型值） ----------
    rel = {}
    for shift in (0.005, 0.010):
        E = np.array([terms(r[3], release_shift=shift) for r in rows])
        rel[f"{int(shift*1000)}mm"] = short(summarize(rows, v_model(E, mu)))
    res["release_shift"] = rel

    # ---------- 5：推定與未量測參數（重新擬合 μ_r） ----------
    alt = {}
    variants = {
        "baseline_s20": [r[3] for r in configs(layout(BASE, gap_mm=20))],
        "width_center": [layout(r[3], W_cm=(r[1] - 1.5 if r[0] == "exp4" else 5.5), n_total=8)
                         if r[0] in ("exp1", "exp3", "exp4") else replace(r[3], width0=0.070) for r in rows],
        "wheel_t5mm": [replace(r[3], t_wheel=0.005) for r in rows],
    }
    for name, ps in variants.items():
        E = np.array([terms(p) for p in ps])
        m_ = fit_mu(E, v_exp, ps[0])[0]
        alt[name] = {"mu": m_, **short(summarize(rows, v_model(E, m_, 1.0, ps[0])))}
    for name, kk in (("Br_minus10", 0.81), ("Br_plus10", 1.21)):
        m_ = fit_mu(Ez, v_exp, BASE, kk)[0]
        alt[name] = {"mu": m_, **short(summarize(rows, v_model(Ez, m_, kk)))}
    res["config_sensitivity"] = alt

    # ---------- 6：標度律 ----------
    s_ = np.log(np.array(EXP3_SPACING[0], float)); v_ = np.log(np.array(EXP3_SPACING[1]))
    pp = np.log(np.array(EXP3_SPACING[0], float) + BASE.cube[0] * 1000)
    lr = stats.linregress(s_, v_); lrp = stats.linregress(pp, v_)
    tcrit = stats.t.ppf(0.975, len(s_) - 2)
    vm3 = np.array(res["axis_z"]["groups"]["exp3"]["v_model"])
    E3 = np.array([terms(r[3]) for r in rows if r[0] == "exp3"])
    vm3_nf = v_model(E3, 0.0)
    loo = [float(stats.linregress(np.delete(pp, i), np.delete(v_, i)).slope) for i in range(len(s_))]
    W = np.array(EXP4_WIDTH[0]); vw = np.array(EXP4_WIDTH[1]); pw = -2 / 3
    m1, b1_ = np.polyfit(W, vw ** pw, 1)
    vm4 = np.array(res["axis_z"]["groups"]["exp4"]["v_model"])
    mm_, bm = np.polyfit(W, vm4 ** pw, 1)
    c = BASE.cube[1] * 1000
    res["scaling"] = {"slope_gap": float(lr.slope), "slope": float(lrp.slope), "slope_se": float(lrp.stderr),
                      "slope_CI95": [float(lrp.slope - tcrit * lrp.stderr), float(lrp.slope + tcrit * lrp.stderr)],
                      "slope_leave_one_out": loo, "model_slope": float(stats.linregress(pp, np.log(vm3)).slope),
                      "model_slope_frictionless": float(stats.linregress(pp, np.log(vm3_nf)).slope),
                      "D_eff_data_mm": float((-b1_ / m1 * 10 + c) / 2), "D_eff_model_mm": float((-bm / mm_ * 10 + c) / 2),
                      "width_lin_r": float(np.corrcoef(W, vw ** pw)[0, 1])}

    # ---------- 7：數值收斂 ----------
    e0, d0 = terms(BASE)
    e1, d1 = terms(replace(BASE, n_sub=3, wheel_grid=(5, 24, 3)))
    res["convergence"] = {"v_default": float(v_model(np.array([[e0, d0]]), mu)[0]),
                          "v_refined": float(v_model(np.array([[e1, d1]]), mu)[0])}

    with open(os.path.join(OUT, "審稿補充分析.json"), "w", encoding="utf-8") as f_:
        json.dump(res, f_, ensure_ascii=False, indent=1, default=float)
    z = res["axis_z"]
    print("main", {k: z[k] for k in ("mu", "mu_CI95", "mu_v_space", "rmse", "rmse_v_space_fit", "rmse_const", "R2",
                                     "rmse_dedup", "rmse_const_dedup", "n_independent")})
    for g, v in z["groups"].items():
        print("  ", g, {k: round(v[k], 2) for k in ("rmse_model", "rmse_group_mean", "mean_bias", "delta_exp", "delta_model")})
    for key in ("axis_z_k_only", "axis_z_k_mu", "axis_y_k_only", "axis_y_k_mu", "downforce_k_mu",
                "downforce_mu_only", "downforce_share", "gate_fixed8", "release_shift", "config_sensitivity",
                "scaling", "convergence"):
        print(key, json.dumps(res[key], default=lambda o: round(float(o), 4)))
    y = res["axis_y"]
    print("axis_y", round(y["mu"], 4), round(y["rmse"], 2), {g: round(y["groups"][g]["delta_model"], 1) for g in GROUPS})


if __name__ == "__main__":
    main()
