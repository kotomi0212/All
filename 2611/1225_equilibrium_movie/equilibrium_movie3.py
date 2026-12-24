"""視覚環境(背景)が動くと平衡点が動く動画(地面に直接立つ倒立振子+VRヘッドセット)。
見えている映像は黒背景+白点群。背景を 静止 → 等速 → 正弦波速度 で動かす。平衡点は背景の動く向きと同じ向き(比例)。
"""
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch, Polygon, FancyBboxPatch
from equilibrium_movie2 import build, T1, T2, T_END, FPS, F_SIN, VB, L

HERE = Path(__file__).resolve().parent
t, u, th_eq, th = build("visual")
off = np.cumsum(u) * 0.002
fr = np.arange(0, T_END, 1 / FPS); idx = (fr * 500).astype(int)
d = L * np.sin(th) * 100; deq = L * np.sin(th_eq) * 100

rng = np.random.default_rng(7)
N, W = 160, 5.0                       # 点数, 周期幅(表示範囲±2.2より広くして折り返しを隠す)
dx0 = rng.uniform(-W / 2, W / 2, N); dy = rng.uniform(0.05, 1.75, N); dsz = rng.uniform(4, 16, N)

fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
ax = fig.add_axes([0.04, 0.34, 0.92, 0.58]); axt = fig.add_axes([0.08, 0.07, 0.88, 0.2])
ax.set_xlim(-2.2, 2.2); ax.set_ylim(-0.5, 2.4); ax.set_aspect("equal"); ax.axis("off")
ax.add_patch(Rectangle((-2.2, 0), 4.4, 1.8, color="black", zorder=0))               # VR内の映像(黒背景)
dots = ax.scatter(dx0, dy, s=dsz, c="white", zorder=1, linewidths=0)
ax.add_patch(Rectangle((-2.2, -0.04), 4.4, 0.04, color="#888", zorder=2))             # 地面
ax.add_patch(Rectangle((-0.12, 0), 0.34, 0.05, color="#4fc3f7", zorder=4))            # 足
ax.add_patch(Circle((0, 0.0), 0.035, color="#fff", zorder=6))                         # 足首(支点)
ax.plot([0, 0], [0, 1.4], "--", color="#888", lw=1.5, zorder=2)
ax.text(0.05, 1.66, "θ = 0 (鉛直)", ha="left", color="#bbb", fontsize=12, zorder=9)
eq_line, = ax.plot([], [], "--", color="#ff7a3d", lw=2.5, zorder=3)
eq_txt = ax.text(0, 1.5, "", color="#ff7a3d", fontsize=14, fontweight="bold", zorder=9)
rod, = ax.plot([], [], color="#4fc3f7", lw=7, zorder=5, solid_capstyle="round")
com = Circle((0, L), 0.05, color="#e0a000", ec="#fff", lw=1.5, zorder=7); ax.add_patch(com)
head = Circle((0, 0), 0.13, color="#f2c9a0", ec="#222", lw=1.5, zorder=6); ax.add_patch(head)
strap = Polygon([[0, 0]] * 4, closed=True, color="#555", zorder=7); ax.add_patch(strap)
hmd = Polygon([[0, 0]] * 4, closed=True, fc="#2b2b33", ec="#aaa", lw=1.5, zorder=8); ax.add_patch(hmd)
lens = Circle((0, 0), 0.025, color="#6ad", zorder=9); ax.add_patch(lens)
ax.text(-2.15, 1.72, "VR内の映像: 黒背景＋白点群", color="#ddd", fontsize=12, va="center", zorder=9)
arr = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>", mutation_scale=22, color="#176a78", lw=4, zorder=7); ax.add_patch(arr)
arr_txt = ax.text(0, -0.4, "", color="#176a78", fontsize=14, ha="center", fontweight="bold")
title = ax.text(-2.15, 2.38, "", fontsize=19, fontweight="bold", va="top")
sub = ax.text(-2.15, 2.14, "", fontsize=14, va="top", color="#333")
ax.text(2.15, 2.38, "前 →", ha="right", va="top", fontsize=13, color="#555")

axt.set_xlim(0, T_END); axt.set_ylim(-45, 45); axt.axhline(0, color="#999", lw=1, ls=":")
for a, b, c in ((0, T1, "#176a78"), (T1, T2, "#d44c17"), (T2, T_END, "#7b5ea7")): axt.axvspan(a, b, color=c, alpha=0.08)
axt.set_ylabel("重心変位 d [cm]\n(足元に対し前が+)", fontsize=11); axt.set_xlabel("時間 [s]", fontsize=11)
axt.plot(t[::10], deq[::10], "--", color="#d44c17", lw=2, label="平衡点(理論: L sinθeq)")
trace, = axt.plot([], [], color="#222", lw=1.3, label="重心変位(ノイズ入り)")
cur, = axt.plot([], [], "o", color="#e0a000", mec="#222")
axt.legend(loc="upper left", fontsize=10, ncol=2)

names = ("① 地面に立つ・背景(白点群)は静止", "② 背景を等速で動かす", "③ 背景を正弦波で動かす")
subs = ("平衡点は 0(鉛直) → 0 を境にノイズでゆらゆら",
        f"背景速度 {VB:.0f} m/s → 平衡点が背景の動く向きへずれ、そのまわりでゆらゆら",
        f"背景速度 {VB:.0f}·cos(2π·{F_SIN} t) → 平衡点が背景の動く向きに合わせて前後に揺れる")

def P(th_, uu, w):   # 棒に沿ってuu(上)、前方にw の点
    return np.array([uu * np.sin(th_) + w * np.cos(th_), uu * np.cos(th_) - w * np.sin(th_)])

def update(k):
    i = idx[k]; tk = t[i]; ph = 0 if tk < T1 else (1 if tk < T2 else 2)
    title.set_text(names[ph]); sub.set_text(subs[ph])
    a = th[i]; UH = L + 0.24
    dots.set_offsets(np.c_[((dx0 + off[i] + W / 2) % W) - W / 2, dy])
    rod.set_data([0, P(a, UH - 0.1, 0)[0]], [0, P(a, UH - 0.1, 0)[1]])
    com.center = tuple(P(a, L, 0)); head.center = tuple(P(a, UH, 0))
    hmd.set_xy([P(a, UH + 0.08, 0.04), P(a, UH + 0.08, 0.3), P(a, UH - 0.07, 0.3), P(a, UH - 0.07, 0.04)])
    strap.set_xy([P(a, UH + 0.02, 0.02), P(a, UH + 0.02, -0.1), P(a, UH - 0.02, -0.1), P(a, UH - 0.02, 0.02)])
    lens.center = tuple(P(a, UH + 0.005, 0.31))
    e = th_eq[i]; ex, ey = np.sin(e) * 1.45, np.cos(e) * 1.45
    eq_line.set_data([0, ex], [0, ey])
    eq_txt.set_position((ex - 0.04 if ex < 0 else ex + 0.04, ey + 0.04)); eq_txt.set_ha("right" if ex < 0 else "left")
    eq_txt.set_text("平衡点 = 0" if ph == 0 else "平衡点")
    r = u[i] / VB
    arr.set_positions((0, -0.22), (0.6 * r, -0.22))
    arr_txt.set_text("" if ph == 0 else f"背景(白点群)の速度 v = {u[i]:+.2f} m/s (右向き+)")
    trace.set_data(t[:i:5], d[:i:5]); cur.set_data([tk], [d[i]])

out = HERE / "equilibrium_shift_visual.mp4"
writer = FFMpegWriter(fps=FPS, bitrate=4000, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
with writer.saving(fig, str(out), 100):
    for k in range(len(fr)):
        update(k); writer.grab_frame()
print("saved", out)


