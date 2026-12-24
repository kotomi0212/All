"""「重心動揺を見ただけでは平衡点は決まらない」ことの理論図。モデルは eq_model.py。"""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from eq_model import *

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
r = simulate(); t = r["t"]; cm = lambda a: L * np.sin(a) * 100
CA, CB, CG, CH = "#d44c17", "#7b5ea7", "#176a78", "#222"

fig = plt.figure(figsize=(14, 11.5), dpi=110)
gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.15, 1.15], hspace=0.38, wspace=0.18, left=0.07, right=0.97, top=0.96, bottom=0.06)

# ---- 1) ブロック図と式
ax = fig.add_subplot(gs[0, :]); ax.axis("off"); ax.set_xlim(0, 14); ax.set_ylim(-0.6, 4.6)
def box(x, y, w, h, txt, c):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc="white", ec=c, lw=2.2)); ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=12, color=c)
def arrow(x0, x1, y, txt=""):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=16, lw=2, color="#333")); ax.text((x0 + x1) / 2, y + 0.18, txt, ha="center", fontsize=11)
ax.text(0.0, 4.4, "モデル:  視覚速度 u → [H] → 平衡点 z → [G] → 重心角 θ(+ノイズ n)   観測できるのは θ(重心動揺)だけ", fontsize=14, fontweight="bold", va="center")
arrow(0.3, 1.5, 3.2, "u (背景速度)"); box(1.5, 2.65, 3.4, 1.1, "H(s) = K e^{−s·Td} / (τs+1)\n視覚→平衡点(ゲイン・遅れ)", CA)
arrow(4.9, 6.3, 3.2, "z = H·u\n(見えない)"); box(6.3, 2.65, 3.6, 1.1, "G(s) = ωn² / (s²+2ζωn s+ωn²)\n平衡点→重心(体の動特性)", CG)
arrow(9.9, 11.0, 3.2, "G·z"); ax.text(11.25, 3.2, "＋", fontsize=22, ha="center", va="center"); ax.text(11.25, 2.45, "ノイズ n", ha="center", fontsize=11); arrow(11.5, 12.7, 3.2, ""); box(12.7, 2.85, 1.2, 0.7, "θ = 観測", CH)
ax.text(0.0, 1.85, "観測:  θ = G·H·u + n          (平衡点 z = H·u は θ のどこにも直接は現れない)", fontsize=12.5, va="center")
ax.text(0.0, 1.25, "① 即応の仮定 z=K·u は誤り:  H は周波数でゲイン|H|(f)・位相∠H(f)が変わる(橙)。\n     θ の局所平均・移動平均は G も通るのでさらに歪む(黒太線 = G·H)。", fontsize=11, va="center", linespacing=1.5)
ax.text(0.0, 0.5, "② u が分かっても、決まるのは積 G·H だけ:  (G, H) と (G·F⁻¹, F·H) は G·H が同じ → 同一の θ。\n     F は任意の安定・プロパな伝達関数 → z = H·u は θ から一意に決まらない(右下の図B)。", fontsize=11, va="center", linespacing=1.5)
ax.text(0.0, -0.35, f"数値: H(定常ゲイン {np.degrees(K):.1f}°/(m/s), τ={TAU}s, Td={TD}s)   世界A: G(0.6Hz, ζ=0.35)   世界B: G_B = G_A/(τx s+1), H_B = (τx s+1)·H_A, τx={TAU_X}s", fontsize=10.5, color="#555", va="center")

# ---- 2) ボード線図
f = np.logspace(-2, np.log10(2.0), 400)
HA = H_freq(f) / K; HB = HA * F_freq(f); GA = G_freq(f, WN_A, ZETA_A); GB = GB_freq(f)
ph = lambda z: np.degrees(np.unwrap(np.angle(z)))
axg = fig.add_subplot(gs[1, 0]); axp = fig.add_subplot(gs[1, 1])
for z, c, lab, ls, lw in ((HA, CA, "H_A(視覚→平衡点, 世界A)", "-", 2.2), (HB, CB, "H_B = (τx s+1)·H_A(世界B)", "-", 2.2), (GA, CG, "G_A(体, 世界A)", ":", 1.8), (GB, "#4a9", "G_B(体, 世界B)", ":", 1.8), (GA * HA, CH, "G·H(A=B 同一)", "-", 3.5)):
    axg.loglog(f, np.abs(z), color=c, ls=ls, lw=lw, label=lab); axp.semilogx(f, ph(z), color=c, ls=ls, lw=lw)
axg.loglog(f, np.ones_like(f), color="#aaa", lw=2, ls="--", label="即応の仮定 (ゲイン1, 位相0)")
axp.axhline(0, color="#aaa", lw=2, ls="--")
for fx in (F1, F2):
    for a in (axg, axp): a.axvline(fx, color="#999", lw=1)
    axg.text(fx * 1.04, 0.012, f"{fx} Hz", fontsize=10, color="#555")
axg.set_ylim(0.01, 5); axg.set_xlabel("周波数 [Hz]"); axg.set_ylabel("ゲイン(定常ゲイン K で規格化)"); axg.legend(fontsize=8.5, loc="lower left"); axg.set_title("ゲイン: 周波数で変わる(即応=一定1ではない)", fontsize=12)
axp.set_xlabel("周波数 [Hz]"); axp.set_ylabel("位相 [deg]"); axp.set_title("位相: 周波数とともに遅れが増える(むだ時間の分も)", fontsize=12)
axg.grid(True, which="both", alpha=0.25); axp.grid(True, which="both", alpha=0.25)

# ---- 3) 時間波形
w = (t > T3 - 10) & (t < T_END)
a1 = fig.add_subplot(gs[2, 0]); a2 = fig.add_subplot(gs[2, 1], sharex=a1, sharey=a1)
a1.plot(t[w], cm(K * r["u"][w]), color="#aaa", lw=2, ls="--", label="即応の仮定 K·u")
a1.plot(t[w], cm(r["zA"][w]), color=CA, lw=2.2, label="真の平衡点 z = H·u")
a1.plot(t[w], cm(r["th"][w]), color=CH, lw=0.9, alpha=0.8, label="観測: 重心動揺 θ")
a1.plot(t[w], cm(causal_ma(r["th"], 1.5)[w]), color="#2a6fd0", lw=2, label="動揺だけから求めた平衡点(1.5 s移動平均)")
a1.set_title("A: 0.1→0.4 Hz。即応の仮定も移動平均も 真の z と ゲイン・位相がずれる", fontsize=12)
a2.plot(t[w], cm(r["zA"][w]), color=CA, lw=2.2, label="世界Aの平衡点 z_A")
a2.plot(t[w], cm(r["zB"][w]), color=CB, lw=2.2, label="世界Bの平衡点 z_B")
a2.plot(t[w], cm(r["th"][w]), color=CH, lw=2.4, label="観測された重心動揺 θ(A,Bで同一)")
a2.plot(t[w], cm(r["thB"][w]), color="#f5c518", lw=0.9, ls="--", label="θ を世界Bで再現しても重なる")
a2.set_title("B: 同じ重心動揺(黒)でも 平衡点は A と B で違う → 動揺から z は描けない", fontsize=12)
for a in (a1, a2): a.set_xlabel("時間 [s]"); a.legend(fontsize=8.5, loc="upper left", ncol=1); a.grid(alpha=0.25)
a1.set_ylabel("重心変位換算 [cm]"); a1.set_ylim(-55, 60)
fig.savefig("equilibrium_theory.png"); print("saved")

