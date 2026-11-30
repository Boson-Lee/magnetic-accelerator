# -*- coding: utf-8 -*-
"""
繪製報告用的 6 張圖（依 nature-figure 圖表規範：先定結論、再畫圖；
最終尺寸作圖、≥5 pt 字級、可編輯文字、對齊與碰撞檢查）。
需先執行 run_all.py 產生 ../圖表/模擬結果.json 與 source_data/*.csv。
"""
import csv, json, os
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from audit_panel_alignment import require_matplotlib_panel_alignment

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "圖表")
SRC = os.path.join(OUT, "source_data")
QA = os.path.join(OUT, "qa")
os.makedirs(QA, exist_ok=True)
R = json.load(open(os.path.join(OUT, "模擬結果.json"), encoding="utf-8"))

MM = 1 / 25.4
FULL_W = 145 * MM        # 報告版心 146 mm（zh-tw-academic 預設），以原尺寸置入
SINGLE_W = 115 * MM
FS = 8.5                 # 報告圖說 10.5 pt → 圖內文字約 0.8 倍

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft JhengHei", "Arial", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": FS,
    "axes.labelsize": FS,
    "axes.titlesize": FS,
    "xtick.labelsize": FS - 1,
    "ytick.labelsize": FS - 1,
    "legend.fontsize": FS - 1,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "lines.linewidth": 1.4,
    "legend.frameon": False,
    "axes.unicode_minus": False,
    "mathtext.fontset": "dejavusans",
})

# 色盤：中性（實驗數據）＋訊號（數值模擬）＋強調（理論模型）
PAL = {"data": "#272727", "sim": "#0F4D92", "theory": "#B64342",
       "neutral_light": "#CFCECE", "neutral_mid": "#767676", "magnet": "#E9C46A",
       "wheel": "#3775BA", "start": "#0F4D92", "end": "#42949E"}


def read_csv(name):
    with open(os.path.join(SRC, name), encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def hatch_cells(ax, xc, yc, hx, hy, mask):
    """以灰底斜線覆蓋不可行的格子。"""
    for i, y in enumerate(yc):
        for j, x in enumerate(xc):
            if mask[i, j]:
                ax.add_patch(Rectangle((x - hx, y - hy), 2 * hx, 2 * hy, fc="#D9D9D9", ec="none", zorder=1.5))
                ax.plot([x], [y], "x", color="#767676", ms=4, mew=0.8, zorder=1.6)


def panel_label(ax, letter, dx=-30, dy=4):
    """以固定點數偏移放置小寫粗體面板標籤。"""
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(dx, dy),
                textcoords="offset points", fontsize=FS + 1, fontweight="bold", va="bottom", ha="left")


def save(fig, name, multi=True, **align_kw):
    base = os.path.join(OUT, name)
    if multi:
        require_matplotlib_panel_alignment(
            fig, json_out=os.path.join(QA, f"{name}.alignment.json"),
            overlay_svg=os.path.join(QA, f"{name}.alignment.svg"),
            tolerance_pt=1.5, gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True, **align_kw)
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".svg")
    fig.savefig(base + ".png", dpi=600)
    plt.close(fig)


# ------------------------------------------------------------------ 圖1
def fig1():
    """結論：起點端 4 對分開擺放的磁鐵向下游收攏、遠離磁輪，斥力的 x 分量不抵消，合力指向下游。"""
    _, rows = read_csv("fig1_track_geometry.csv")
    C = np.array(rows, float)
    xw = 75.0; yw = R["wheel_y_mm"]; xg = R["x_gate_mm"]
    pitch = C[2, 0] - C[0, 0] if C[2, 0] > C[0, 0] else 30.0
    half = np.tan(np.radians(5.0))
    fig, ax = plt.subplots(figsize=(FULL_W, 112 * MM), layout="constrained")
    ax.add_patch(Rectangle((-12, -50), 350, 100, fc="#F2F2F2", ec=PAL["neutral_light"], lw=0.6, zorder=0))
    ax.text(250, -53, "鋼板 350×100 mm（位置示意）", ha="left", va="top", fontsize=FS - 1.5, color=PAL["neutral_mid"])
    for x, y in C:
        ax.add_patch(Rectangle((x - 7.5, y - 7.5), 15, 15, fc=PAL["magnet"], ec="#4D4D4D", lw=0.6, zorder=2))
    top = C[C[:, 1] > 0]
    y0 = top[0, 1]
    # 實驗二才使用的後 4 對位置（虛線）
    for i in range(4, 8):
        x = i * pitch; w = y0 - x * half
        for s_ in (1, -1):
            ax.add_patch(Rectangle((x - 7.5, s_ * w - 7.5), 15, 15, fc="none", ec=PAL["neutral_mid"], lw=0.6, ls=(0, (2, 2)), zorder=2))
    ax.text(7 * pitch + 12, 0, "虛線：實驗二才放\n磁鐵的位置", ha="left", va="center", fontsize=FS - 1.5, color=PAL["neutral_mid"])
    ax.plot([xw, xw], [-yw, yw], color=PAL["neutral_mid"], lw=2.0, solid_capstyle="butt", zorder=3)
    for s_ in (1, -1):
        ax.add_patch(Rectangle((xw - 20, s_ * yw - 5), 40, 10, fc=PAL["wheel"], ec="#272727", lw=0.6, zorder=3))
    for x, y in top:
        d = np.array([xw - x, yw - y]); r = np.linalg.norm(d); u = d / r
        L = 30 * (75 / r) ** 2
        ax.add_patch(FancyArrowPatch((x + u[0] * 11, y + u[1] * 11), (x + u[0] * (11 + L), y + u[1] * (11 + L)),
                                     arrowstyle="-|>", mutation_scale=7, color=PAL["theory"], lw=0.9, zorder=4))
    ax.add_patch(FancyArrowPatch((xw + 4, 0), (xw + 40, 0), arrowstyle="-|>", mutation_scale=11,
                                 color="#272727", lw=1.8, zorder=4))
    ax.text(xw + 22, 6, "合力 $F_x$", va="bottom", ha="center")
    ax.axvline(xg, color=PAL["neutral_mid"], ls="--", lw=0.8)
    ax.text(xg + 3, 108, "光電閘\n（最後一對 +50 mm）", ha="left", va="center", color=PAL["neutral_mid"], fontsize=FS - 1)
    ax.add_patch(FancyArrowPatch((150, -86), (220, -86), arrowstyle="-|>", mutation_scale=9, color="#272727", lw=0.9))
    ax.text(185, -80, "運動方向", ha="center", va="bottom")
    ax.text(xw + 23, yw, "磁輪", va="center", ha="left")
    yi = y0 - 7.5
    ax.annotate("", xy=(-18, yi), xytext=(-18, -yi),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color="#272727", shrinkA=0, shrinkB=0))
    ax.text(-21, 0, "軌道寬度 W\n（內側邊緣）", rotation=90, va="center", ha="right", fontsize=FS - 1)
    bot = C[C[:, 1] < 0]
    x1, x2 = bot[0, 0] + 7.5, bot[1, 0] - 7.5
    yb = bot[0, 1] - 11
    ax.annotate("", xy=(x1, yb), xytext=(x2, yb),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color="#272727", shrinkA=0, shrinkB=0))
    ax.annotate("間距 s", xy=(0.5 * (x1 + x2), yb - 1), xytext=(-6, -16), textcoords="offset points",
                ha="left", va="top", fontsize=FS - 1,
                arrowprops=dict(arrowstyle="-", lw=0.5, color=PAL["neutral_mid"], shrinkA=0, shrinkB=1))
    ax.text(275, 72, "紅箭頭：磁鐵對上側磁輪\n的斥力（長度示意大小）", fontsize=FS - 1.5,
            color=PAL["theory"], ha="center", va="center")
    ax.set_xlim(-48, 340); ax.set_ylim(-118, 118); ax.set_aspect("equal")
    ax.set_xlabel("x（沿運動方向）/ mm"); ax.set_ylabel("y（輪軸方向）/ mm")
    save(fig, "fig1_模型幾何", multi=False)


# ------------------------------------------------------------------ 圖2
def fig2():
    """結論：位能在軌道內部有最高點；釋放後沿下坡加速，終點速度由位能落差決定。"""
    _, pf = read_csv("fig2_potential_force.csv"); pf = np.array(pf, float)
    _, tr = read_csv("fig2_trajectory.csv"); tr = np.array(tr, float)
    _, mg = read_csv("fig1_track_geometry.csv"); mx = np.unique(np.array(mg, float)[:, 0])
    x0, xg = R["x_release_mm"], R["x_gate_mm"]
    fig, axs = plt.subplots(3, 1, figsize=(SINGLE_W, 118 * MM), sharex=True, layout="constrained")
    axs[0].plot(pf[:, 0], pf[:, 1], color=PAL["sim"])
    axs[0].set_ylabel("磁位能 U / mJ")
    xp = R["x_peak_mm"]; up = pf[:, 1].max(); u0 = np.interp(x0, pf[:, 0], pf[:, 1])
    axs[0].plot([xp], [up], "o", ms=4, mfc="white", mec=PAL["theory"], mew=1.0)
    axs[0].plot([x0], [u0], "o", ms=4, color=PAL["theory"])
    axs[0].annotate("位能最高點", xy=(xp - 2, up), xytext=(-78, up * 0.93),
                    ha="left", va="center", fontsize=FS - 1,
                    arrowprops=dict(arrowstyle="-", lw=0.6, color=PAL["neutral_mid"], shrinkA=2, shrinkB=3))
    axs[0].annotate("釋放點", xy=(x0 + 2, u0), xytext=(103, up * 1.0),
                    ha="left", va="center", fontsize=FS - 1,
                    arrowprops=dict(arrowstyle="-", lw=0.6, color=PAL["neutral_mid"], shrinkA=2, shrinkB=3))
    axs[1].plot(pf[:, 0], pf[:, 2], color=PAL["sim"])
    axs[1].axhline(0, color=PAL["neutral_light"], lw=0.8)
    axs[1].set_ylabel("$F_x$ / mN")
    axs[2].plot(tr[:, 1], tr[:, 2], color=PAL["data"])
    axs[2].set_ylabel("速度 / cm s$^{-1}$")
    axs[2].set_xlabel("磁輪位置 x / mm")
    axs[2].text(-78, 30, f"終點速度\n{tr[-1, 2]:.1f} cm/s", ha="left", va="center", fontsize=FS - 1)
    for ax, letter in zip(axs, "abc"):
        for x in mx:
            ax.axvspan(x - 7.5, x + 7.5, color=PAL["magnet"], alpha=0.22, lw=0)
        ax.axvline(xg, color=PAL["neutral_mid"], ls="--", lw=0.8)
        panel_label(ax, letter)
    axs[0].text(xg + 3, axs[0].get_ylim()[1] * 0.92, "光電閘", fontsize=FS - 1, color=PAL["neutral_mid"], va="top")
    axs[2].set_ylim(0, 40)
    save(fig, "fig2_位能受力速度")


# ------------------------------------------------------------------ 圖3
def fig3():
    """結論：同一個擬合參數下，模型重現各組實驗的趨勢方向；間距最吻合，夾角與寬度幅度偏小。"""
    rows = R["rows"]
    sel = lambda e: [q for q in rows if q["exp"] == e]
    fig, axs = plt.subplots(2, 2, figsize=(FULL_W, 118 * MM), layout="constrained")
    spec = [("exp1", "軌道夾角 θ / °"), (None, "磁鐵數量 / 顆"), ("exp3", "磁鐵間距 s（邊緣空隙）/ mm"), ("exp4", "軌道寬度 W（內側邊緣）/ cm")]
    for ax, (key, xl), letter in zip(axs.flat, spec, "abcd"):
        groups = [("exp2s", "o", "放起點"), ("exp2e", "s", "放終點")] if key is None else [(key, "o", None)]
        for g, mk, lab in groups:
            q = sel(g); X = [z["x"] for z in q]
            ax.plot(X, [z["v_sim"] for z in q], "-", color=PAL["sim"], lw=1.5, zorder=2)
            ax.plot(X, [z["v_th"] for z in q], "--", color=PAL["theory"], lw=1.1, zorder=2)
            ax.plot(X, [z["v_exp"] for z in q], mk, ms=4.5, color=PAL["data"],
                    mfc=PAL["data"] if mk == "o" else "white", mew=1.0, zorder=3)
            if lab:
                ax.annotate(lab, xy=(X[0], q[0]["v_exp"]), xytext=(6, 0 if mk == "o" else -2),
                            textcoords="offset points", ha="left", va="center", fontsize=FS - 1)
                # 模型曲線的配置標示
                ym = 0.5 * (q[0]["v_sim"] + q[1]["v_sim"])
                if mk == "o":
                        ax.annotate("模型（放起點）", xy=(9.0, ym), xytext=(0, -5),
                                textcoords="offset points", ha="center", va="top",
                                fontsize=FS - 2, color=PAL["sim"])
        ax.set_xlabel(xl); ax.set_ylabel("終點速度 / cm s$^{-1}$")
        ax.set_ylim(19, 41)
        panel_label(ax, letter)
    axs[0, 1].set_xticks([8, 10, 12, 14, 16])
    h = [mpl.lines.Line2D([], [], color=PAL["data"], marker="o", ls="none", ms=4.5, label="實驗"),
         mpl.lines.Line2D([], [], color=PAL["theory"], ls="--", lw=1.1, label="理論模型（連續偶極線）"),
         mpl.lines.Line2D([], [], color=PAL["sim"], ls="-", lw=1.5, label="數值模擬（主模型）")]
    fig.legend(handles=h, loc="outside upper center", ncol=3)
    save(fig, "fig3_實驗理論模擬比較")


# ------------------------------------------------------------------ 圖4
def fig4():
    """結論：間距遵守 v ∝ s^(-1/2)；寬度使 1/v 線性下降。"""
    from data import EXP3_SPACING, EXP4_WIDTH
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 62 * MM), layout="constrained")
    s, v = np.array(EXP3_SPACING[0], float), np.array(EXP3_SPACING[1])
    p = s + 15                                   # 中心距 = 邊緣空隙 + 15 mm
    vm = np.array([q["v_sim"] for q in R["rows"] if q["exp"] == "exp3"])
    ss = np.geomspace(28.5, 52, 50)
    axs[0].plot(ss, np.exp(R["pitch_intercept"]) * ss ** R["pitch_exponent"], "-", color=PAL["data"], lw=1.0,
                label=f"實驗擬合：斜率 {R['pitch_exponent']:.2f}")
    vnf = np.array(R["exp3_frictionless"])
    snf = np.polyfit(np.log(p), np.log(vnf), 1)[0]
    axs[0].plot(p, vnf, "^:", ms=3.5, color=PAL["theory"], lw=1.0, mfc="white",
                label=f"無摩擦模型：斜率 {snf:.2f}")
    axs[0].plot(ss, vnf[0] * (ss / 30) ** -0.5, "--", color=PAL["neutral_mid"], lw=0.9, label="無限長連續線極限：-0.50")
    axs[0].plot(p, vm, "s-", ms=3.5, color=PAL["sim"], lw=1.0, mfc="white",
                label=f"數值模擬：斜率 {R['pitch_exponent_model']:.2f}")
    axs[0].plot(p, v, "o", ms=4.5, color=PAL["data"], label="實驗")
    axs[0].set_xscale("log"); axs[0].set_yscale("log")
    axs[0].set_xticks([30, 35, 40, 45, 50], ["30", "35", "40", "45", "50"])
    axs[0].set_yticks([20, 24, 28, 32, 36], ["20", "24", "28", "32", "36"])
    axs[0].minorticks_off()
    axs[0].set_xlabel("磁鐵中心距 s + 15 mm / mm（對數）"); axs[0].set_ylabel("終點速度 / cm s$^{-1}$（對數）")
    axs[0].set_ylim(19, 40)
    axs[0].legend(loc="lower left", fontsize=FS - 2, handlelength=1.6, borderaxespad=0.2)
    W, vw = np.array(EXP4_WIDTH[0]), np.array(EXP4_WIDTH[1])
    m1, b1 = R["width_fit"]
    WW = np.linspace(5.3, 7.7, 20)
    axs[1].plot(WW, (m1 * WW + b1) * 100, "-", color=PAL["sim"], label=f"線性擬合（r = {R['width_lin_r']:.2f}）")
    axs[1].plot(W, 100 * vw ** (-2 / 3), "o", ms=4.5, color=PAL["data"], label="實驗")
    axs[1].set_xlabel("軌道寬度 W（內側邊緣）/ cm"); axs[1].set_ylabel("$v^{-2/3}$ / 10$^{-2}$ (cm/s)$^{-2/3}$")
    axs[1].legend(loc="upper right")
    for ax, letter in zip(axs, "ab"):
        panel_label(ax, letter)
    save(fig, "fig4_標度律")


# ------------------------------------------------------------------ 圖5
def fig5():
    """結論：光電閘跟著最後一對磁鐵移動；在低摩擦的主模型中，16 顆的位能落差最大。"""
    _, rows = read_csv("fig5_exp2_potential_profiles.csv"); P = np.array(rows, float)
    G_ = R["exp2_gate_mm"]
    fig, ax = plt.subplots(figsize=(SINGLE_W, 66 * MM), layout="constrained")
    styles = [(1, "all16", "16 顆（全部）", PAL["data"], "-", 6), (2, "start8", "放起點 8 顆", PAL["start"], "-", 6),
              (3, "end8", "放終點 8 顆", PAL["end"], "--", 12)]
    for col, key, lab, c, ls, dx in styles:
        ax.plot(P[:, 0], P[:, col], ls, color=c)
        ax.plot([], [], ls, color=c, label=lab)
    for col, key, lab, c, ls, dx in styles:
        xg = G_[key]; ig = np.argmin(abs(P[:, 0] - xg))
        top = P[:, col].max(); bot = P[ig, col]
        ax.annotate("", xy=(xg + dx, bot), xytext=(xg + dx, top),
                    arrowprops=dict(arrowstyle="<->", color=c, lw=0.9, shrinkA=0, shrinkB=0))
        ax.hlines(top, P[np.argmax(P[:, col]), 0], xg + dx, colors=c, lw=0.5, linestyles=":")
        ax.hlines(bot, xg, xg + dx, colors=c, lw=0.5, linestyles=":")
    for xg, lab in [(G_["start8"], "閘（放起點 8 顆）"), (G_["all16"], "閘（16 顆、放終點）")]:
        ax.axvline(xg, color=PAL["neutral_mid"], lw=0.8, ls="--")
        ax.text(xg - 2, -0.9, lab, ha="right", va="center", fontsize=FS - 1.5, color=PAL["neutral_mid"])
    fig.legend(loc="outside upper center", ncol=3)
    ax.set_xlim(-40, G_["all16"] + 35); ax.set_ylim(-1.6, P[:, 1:].max() * 1.08)
    ax.set_xlabel("磁輪位置 x / mm"); ax.set_ylabel("磁位能 U / mJ")
    save(fig, "fig5_實驗二位能剖面", multi=False)


# ------------------------------------------------------------------ 圖6
def fig6():
    """結論：小夾角、大寬度、緊密間距最佳；間距大時增加磁鐵反而變慢。"""
    A = R["scan_angle_width"]; B = R["scan_spacing_N"]
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 66 * MM), layout="constrained")
    Z = np.array(A["v"]); ang = np.array(A["angles"]); wid = np.array(A["widths"])
    m0 = axs[0].pcolormesh(np.r_[wid - .25, wid[-1] + .25], np.r_[ang - 2.5, ang[-1] + 2.5], Z,
                           cmap="Blues", vmin=20, vmax=44, shading="flat", rasterized=True)
    # 可行性：兩排末端不得重疊（末端半寬 ≥ 7.5 mm），磁鐵排須在 350 mm 鋼板內
    # 可行性（run_all.py 計算）：兩排末端不重疊
    bad0 = ~np.array(A["feasible"])
    hatch_cells(axs[0], wid, ang, 0.25, 2.5, bad0)
    Zm = np.where(bad0, -np.inf, Z)
    tested = [(w, 10) for w in (5.5, 6.0, 6.5, 7.0, 7.5)] + [(7.0, 20), (7.0, 30)]
    axs[0].plot(*zip(*tested), "o", mfc="none", mec="#272727", ms=5, mew=0.9, label="已實驗的組合")
    i, j = np.unravel_index(np.argmax(Zm), Z.shape)
    axs[0].plot(wid[j], ang[i], "*", color=PAL["theory"], ms=9, label=f"預測最佳（{Z[i, j]:.0f} cm/s）")
    axs[0].set_xlabel("軌道寬度 W（內側邊緣）/ cm"); axs[0].set_ylabel("軌道夾角 θ / °")
    axs[0].set_yticks(ang)
    Z2 = np.array(B["v"]); sp = np.array(B["spacings"]); Ns = np.array(B["N"])
    m1 = axs[1].pcolormesh(np.r_[Ns - 2, Ns[-1] + 2], np.r_[sp - 2.5, sp[-1] + 2.5], Z2,
                           cmap="Blues", vmin=20, vmax=44, shading="flat", rasterized=True)
    bad1 = ~np.array(B["feasible"])
    hatch_cells(axs[1], Ns, sp, 2, 2.5, bad1)
    tested_b = [(8, s_) for s_ in (15, 20, 25, 30, 35)] + [(12, 15), (16, 15)]
    axs[1].plot(*zip(*tested_b), "o", mfc="none", mec="#272727", ms=7, mew=0.9, zorder=5)
    # 每一列在可行範圍內的最佳磁鐵數
    Z2m = np.where(bad1, -np.inf, Z2)
    best = [Ns[np.argmax(r)] for r in Z2m]
    axs[1].plot(best, sp, "*", color=PAL["theory"], ms=9, label="該間距下的最佳數量")
    R["_fig6_best"] = {"a": [float(wid[j]), float(ang[i]), float(Z[i, j])],
                       "b": {int(s): int(b) for s, b in zip(sp, best)},
                       "infeasible_a": int(bad0.sum()), "infeasible_b": int(bad1.sum())}
    axs[1].set_xticks(Ns); axs[1].set_yticks(sp)
    axs[1].set_xlabel("磁鐵總數 / 顆"); axs[1].set_ylabel("磁鐵間距 s（邊緣空隙）/ mm")
    cb = fig.colorbar(m1, ax=axs, location="right", shrink=0.9, pad=0.02)
    cb.set_label("預測終點速度 / cm s$^{-1}$")
    h = [mpl.lines.Line2D([], [], marker="o", ls="none", mfc="none", mec="#272727", ms=5, label="已實驗的組合"),
         mpl.lines.Line2D([], [], marker="*", ls="none", color=PAL["theory"], ms=9, label="可行範圍內預測最佳"),
         mpl.lines.Line2D([], [], marker="x", ls="none", color="#767676", mfc="#D9D9D9", ms=5, mew=0.8, label="物理上不可行（灰底）")]
    fig.legend(handles=h, loc="outside upper center", ncol=3)
    axs[0].legend().remove() if axs[0].get_legend() else None
    for ax, letter in zip(axs, "ab"):
        panel_label(ax, letter)
    save(fig, "fig6_設計參數掃描", exclude_axes=[cb.ax])


# ------------------------------------------------------------------ 圖7
def fig7():
    """結論：磁力強度 k 與摩擦 μ_r 沿一條谷線互相補償；k ≥ 0.95 時放起點一組方向正確，最佳擬合在 k ≈ 1.25。"""
    _, rows = read_csv("fig7_k_mu_valley.csv"); V = np.array(rows, float)
    k, mu, rmse, d2 = V[:, 0], V[:, 1], V[:, 2], V[:, 3]
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 60 * MM), layout="constrained")
    ax = axs[0]
    ax.plot(k, rmse, "-", color=PAL["sim"])
    ax.axhline(rmse.min() * np.sqrt(1.206), color=PAL["neutral_mid"], ls=":", lw=0.8)
    ax.axvline(1.0, color=PAL["theory"], ls="--", lw=0.9)
    ax.text(1.01, rmse.max() * 0.97, "名目剩磁", color=PAL["theory"], fontsize=FS - 1.5, ha="left", va="top")
    ax.text(0.71, rmse.min() * np.sqrt(1.206) + 0.04, "約 95% 範圍", color=PAL["neutral_mid"], fontsize=FS - 1.5, ha="left", va="bottom")
    ax.set_xlabel("磁力縮放係數 k"); ax.set_ylabel("均方根誤差 / cm s$^{-1}$")
    ax2 = axs[1]
    ax2.axhspan(-8.5, 0, color=PAL["neutral_light"], alpha=0.35, lw=0)
    ax2.plot(k, d2, "-", color=PAL["data"])
    ax2.axhline(-7.6, color=PAL["data"], ls=":", lw=0.9)
    ax2.text(0.71, -7.3, "實驗 -7.6", fontsize=FS - 1.5, ha="left", va="bottom")
    ax2.text(1.58, 0.4, "方向錯誤", fontsize=FS - 1.5, ha="right", va="bottom", color=PAL["neutral_mid"])
    ax2.text(1.58, -0.5, "方向正確", fontsize=FS - 1.5, ha="right", va="top", color=PAL["neutral_mid"])
    ax2.axvline(1.0, color=PAL["theory"], ls="--", lw=0.9)
    ax2.set_xlabel("磁力縮放係數 k"); ax2.set_ylabel("放起點 8→16 顆變化量 / cm s$^{-1}$")
    ax2.set_ylim(-8.5, 3.5)
    for a_, letter in zip(axs, "ab"):
        panel_label(a_, letter)
    save(fig, "fig7_磁力與摩擦退化")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7):
        f(); print("ok", f.__name__)
    print("fig6_best", R.get("_fig6_best"))
