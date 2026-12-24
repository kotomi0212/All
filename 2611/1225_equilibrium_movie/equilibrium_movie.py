"""台車が一定加速度で動くとき、倒立振子(重心)の平衡点が慣性力でずれ、そのまわりをノイズでゆらゆらする様子のイメージ動画。

模型: 制御された倒立振子(台車座標系)  θ'' = -wn^2 (θ - θeq(t)) - 2 ζ wn θ' + ノイズ
  θeq = -atan(a/g): 台車が加速度aで動くと慣性力(-ma)が後ろ向きに働き、平衡点は慣性力の向き(進行方向と逆=後ろ)へシフトする。
  重心変位 d = L sinθ (台車に対する前後位置)。前=右。
区間: 0〜T1 台車静止(平衡点=0) / T1〜 一定加速度a印加(平衡点が θeq へ移動)。
"""
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch
import imageio_ffmpeg

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
HERE = Path(__file__).resolve().parent

g, L = 9.81, 1.0           # 重力, 振子長[m]
A = 2.0                    # 台車加速度[m/s^2]
T1, T_END, RAMP = 7.0, 16.0, 0.6
FPS, DT = 25, 1 / 500
wn, zeta = 2 * np.pi * 0.6, 0.35

rng = np.random.default_rng(3)
t = np.arange(0, T_END, DT)
s = np.clip((t - T1) / RAMP, 0, 1); s = s * s * (3 - 2 * s)   # 加速度の立ち上がり(滑らか)
acc = A * s
th_eq = -np.arctan(acc / g)   # 慣性力(-ma, 後ろ向き)の向きへ平衡点がずれる
sig = np.deg2rad(30.0)      # ノイズ強度(見た目の揺れ幅を調整)
th = np.zeros_like(t); om = 0.0
for i in range(1, len(t)):
    alpha = -wn**2 * (th[i-1] - th_eq[i-1]) - 2 * zeta * wn * om + sig * rng.standard_normal() / np.sqrt(DT)
    om += alpha * DT; th[i] = th[i-1] + om * DT
v = np.cumsum(acc) * DT; x = np.cumsum(v) * DT
print("静止区間 std[deg]", np.rad2deg(th[t < T1].std()), " 加速区間 平均[deg]", np.rad2deg(th[t > T1 + 2].mean()), " 理論", -np.rad2deg(np.arctan(A / g)))

fr = np.arange(0, T_END, 1 / FPS); idx = (fr * 500).astype(int)
d = L * np.sin(th) * 100        # 重心変位[cm]
deq = L * np.sin(th_eq) * 100

fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
ax = fig.add_axes([0.04, 0.34, 0.92, 0.58]); axt = fig.add_axes([0.08, 0.07, 0.88, 0.2])
ax.set_xlim(-2.2, 2.2); ax.set_ylim(-0.35, 1.85); ax.set_aspect("equal"); ax.axis("off")
ax.add_patch(Rectangle((-5, -0.22), 10, 0.02, color="#888"))
ticks = [ax.plot([], [], color="#888", lw=1.5)[0] for _ in range(30)]
cart = Rectangle((-0.35, -0.2), 0.7, 0.2, color="#176a78", zorder=3); ax.add_patch(cart)
for wx in (-0.2, 0.2): ax.add_patch(Circle((wx, -0.2), 0.06, color="#333", zorder=4))
ax.plot([0, 0], [0, 1.15], "--", color="#999", lw=1.5, zorder=1)
ax.text(0.04, 1.17, "θ = 0 (鉛直)", ha="left", color="#777", fontsize=12)
eq_line, = ax.plot([], [], "--", color="#d44c17", lw=2.5, zorder=2)
eq_txt = ax.text(0, 1.2, "", ha="center", color="#d44c17", fontsize=14, fontweight="bold")
rod, = ax.plot([], [], color="#222", lw=5, zorder=5, solid_capstyle="round")
bob = Circle((0, L), 0.09, color="#e0a000", ec="#222", lw=2, zorder=6); ax.add_patch(bob)
inert = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>", mutation_scale=22, color="#c0392b", lw=3, zorder=7); ax.add_patch(inert)
inert_txt = ax.text(0, 0, "", color="#c0392b", fontsize=13, ha="center")
acc_arr = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>", mutation_scale=22, color="#176a78", lw=4, zorder=7); ax.add_patch(acc_arr)
acc_txt = ax.text(0, -0.31, "", color="#176a78", fontsize=14, ha="center", fontweight="bold")
title = ax.text(-2.15, 1.83, "", fontsize=19, fontweight="bold", va="top")
sub = ax.text(-2.15, 1.68, "", fontsize=14, va="top", color="#333")
ax.text(2.15, 1.83, "前 →", ha="right", va="top", fontsize=13, color="#555")

axt.set_xlim(0, T_END); axt.set_ylim(-45, 45)
axt.axhline(0, color="#999", lw=1, ls=":")
axt.axvspan(0, T1, color="#176a78", alpha=0.07); axt.axvspan(T1, T_END, color="#d44c17", alpha=0.07)
axt.set_ylabel("重心変位 d [cm]\n(台車に対し前が+)", fontsize=11); axt.set_xlabel("時間 [s]", fontsize=11)
axt.plot(t[::10], deq[::10], "--", color="#d44c17", lw=2, label="平衡点(理論: L sinθeq)")
trace, = axt.plot([], [], color="#222", lw=1.3, label="重心変位(ノイズ入り)")
cur, = axt.plot([], [], "o", color="#e0a000", mec="#222")
axt.legend(loc="upper left", fontsize=10, ncol=2)

def update(k):
    i = idx[k]; tk = t[i]; cx = x[i]
    for j, tk_ in enumerate(ticks):
        xs = (np.floor(cx / 0.5) + j - 14) * 0.5 - cx
        tk_.set_data([xs, xs], [-0.22, -0.28])
    bx, by = L * np.sin(th[i]), L * np.cos(th[i])
    rod.set_data([0, bx], [0, by]); bob.center = (bx, by)
    ex, ey = L * np.sin(th_eq[i]) * 1.12, L * np.cos(th_eq[i]) * 1.12
    eq_line.set_data([0, ex], [0, ey]); eq_txt.set_position((ex - 0.04 if ex < 0 else ex + 0.04, ey + 0.06)); eq_txt.set_ha("right" if ex < 0 else "left")
    moving = tk >= T1
    if moving:
        title.set_text("② 台車に一定加速度を印加"); sub.set_text(f"a = {A:.0f} m/s²  → 慣性力で平衡点が後ろへずれ、新しい平衡点のまわりでゆらゆら")
        eq_txt.set_text("新しい平衡点")
        a_now = acc[i]; ln = 0.5 * a_now / A
        acc_arr.set_positions((0.0, -0.1), (0.0 + ln, -0.1)); acc_txt.set_text(f"加速度 a  (速度 {v[i]:.1f} m/s)")
        inert.set_positions((bx, by), (bx - 0.55 * a_now / A, by)); inert_txt.set_position((bx - 0.55 * a_now / A - 0.05, by - 0.14)); inert_txt.set_text("慣性力 −ma" if a_now > 0.3 else "")
        if a_now < 0.3: inert.set_positions((0, 0), (0, 0))
    else:
        title.set_text("① 台車は静止"); sub.set_text("平衡点は 0(鉛直)  → 0 を境にノイズでゆらゆら")
        eq_txt.set_text("平衡点 = 0")
        acc_arr.set_positions((0, 0), (0, 0)); acc_txt.set_text(""); inert.set_positions((0, 0), (0, 0)); inert_txt.set_text("")
    trace.set_data(t[:i:5], d[:i:5]); cur.set_data([tk], [d[i]])
    return []

writer = FFMpegWriter(fps=FPS, bitrate=4000, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
out = HERE / "equilibrium_shift.mp4"
with writer.saving(fig, str(out), 100):
    for k in range(len(fr)):
        update(k); writer.grab_frame()
print("saved", out)




