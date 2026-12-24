"""平衡点シフト動画(2本): 静止 → 一定 → 正弦波 の3区間。
 cart  : 台車に 静止 → 一定加速度 → 正弦波加速度 を印加。平衡点 θeq = -atan(a/g)(慣性力 -ma の向き)
 visual: 台車は固定、背景(視覚環境)を 静止 → 等速 → 正弦波速度 で動かす。平衡点 θeq は背景の動く向きと同じ向き(比例)
振子は台車座標系で θ'' = -wn^2(θ-θeq) - 2ζ wn θ' + ノイズ。重心変位 d = L sinθ。右=前。
"""
import sys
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

g, L = 9.81, 1.0
A, VB = 2.0, 1.0            # 加速度[m/s^2] / 背景速度[m/s]
TH_MAX = np.deg2rad(11.5)   # 視覚条件でV=VBのときの平衡点
T1, T2, T_END, RAMP, F_SIN = 6.0, 12.0, 24.0, 0.6, 0.25
FPS, DT = 25, 1 / 500
wn, zeta = 2 * np.pi * 0.6, 0.35


def build(mode):
    t = np.arange(0, T_END, DT)
    s = np.clip((t - T1) / RAMP, 0, 1); s = s * s * (3 - 2 * s)
    amp = A if mode == "cart" else VB
    u = np.where(t < T2, amp * s, amp * np.cos(2 * np.pi * F_SIN * (t - T2)))  # 一定→cos正弦波(連続)
    th_eq = -np.arctan(u / g) if mode == "cart" else TH_MAX * u / VB
    rng = np.random.default_rng(3)
    sig = np.deg2rad(30.0)
    th = np.zeros_like(t); om = 0.0
    for i in range(1, len(t)):
        al = -wn**2 * (th[i-1] - th_eq[i-1]) - 2 * zeta * wn * om + sig * rng.standard_normal() / np.sqrt(DT)
        om += al * DT; th[i] = th[i-1] + om * DT
    return t, u, th_eq, th


def run(mode, out):
    t, u, th_eq, th = build(mode); amp = A if mode == "cart" else VB
    pos = np.cumsum(np.cumsum(u) * DT) * DT if mode == "cart" else None     # 台車位置
    off = np.cumsum(u) * DT if mode == "visual" else None                   # 背景の変位
    vel = np.cumsum(u) * DT if mode == "cart" else u
    fr = np.arange(0, T_END, 1 / FPS); idx = (fr * 500).astype(int)
    d = L * np.sin(th) * 100; deq = L * np.sin(th_eq) * 100
    print(mode, "静止 std[deg]", np.rad2deg(th[t < T1].std()), "一定区間 平均[deg]", np.rad2deg(th[(t > T1 + 2) & (t < T2)].mean()))

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    ax = fig.add_axes([0.04, 0.34, 0.92, 0.58]); axt = fig.add_axes([0.08, 0.07, 0.88, 0.2])
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-0.5, 2.05); ax.set_aspect("equal"); ax.axis("off")
    poles = []
    if mode == "visual":
        for j in range(12):
            poles.append(ax.plot([], [], color="#9ec5d6" if j % 2 else "#c9dde6", lw=14 if j % 2 else 7, zorder=0, solid_capstyle="butt")[0])
    ax.add_patch(Rectangle((-5, -0.22), 10, 0.02, color="#888"))
    ticks = [ax.plot([], [], color="#888", lw=1.5)[0] for _ in range(30)] if mode == "cart" else []
    ax.add_patch(Rectangle((-0.35, -0.2), 0.7, 0.2, color="#176a78", zorder=3))
    for wx in (-0.2, 0.2): ax.add_patch(Circle((wx, -0.2), 0.06, color="#333", zorder=4))
    ax.plot([0, 0], [0, 1.15], "--", color="#999", lw=1.5, zorder=1)
    ax.text(0, 1.3, "θ = 0 (鉛直)", ha="center", color="#777", fontsize=12)
    eq_line, = ax.plot([], [], "--", color="#d44c17", lw=2.5, zorder=2)
    eq_txt = ax.text(0, 1.2, "", color="#d44c17", fontsize=14, fontweight="bold")
    rod, = ax.plot([], [], color="#222", lw=5, zorder=5, solid_capstyle="round")
    bob = Circle((0, L), 0.09, color="#e0a000", ec="#222", lw=2, zorder=6); ax.add_patch(bob)
    arr = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>", mutation_scale=22, color="#176a78", lw=4, zorder=7); ax.add_patch(arr)
    arr_txt = ax.text(0, -0.4, "", color="#176a78", fontsize=14, ha="center", fontweight="bold")
    inert = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>", mutation_scale=22, color="#c0392b", lw=3, zorder=7); ax.add_patch(inert)
    inert_txt = ax.text(0, 0, "", color="#c0392b", fontsize=13, ha="center")
    title = ax.text(-2.15, 2.03, "", fontsize=19, fontweight="bold", va="top")
    sub = ax.text(-2.15, 1.88, "", fontsize=14, va="top", color="#333")
    ax.text(2.15, 2.03, "前 →", ha="right", va="top", fontsize=13, color="#555")

    axt.set_xlim(0, T_END); axt.set_ylim(-45, 45); axt.axhline(0, color="#999", lw=1, ls=":")
    for a, b, c in ((0, T1, "#176a78"), (T1, T2, "#d44c17"), (T2, T_END, "#7b5ea7")): axt.axvspan(a, b, color=c, alpha=0.08)
    axt.set_ylabel("重心変位 d [cm]\n(台車に対し前が+)", fontsize=11); axt.set_xlabel("時間 [s]", fontsize=11)
    axt.plot(t[::10], deq[::10], "--", color="#d44c17", lw=2, label="平衡点(理論: L sinθeq)")
    trace, = axt.plot([], [], color="#222", lw=1.3, label="重心変位(ノイズ入り)")
    cur, = axt.plot([], [], "o", color="#e0a000", mec="#222")
    axt.legend(loc="upper left", fontsize=10, ncol=2)

    names = {"cart": ("① 台車は静止", "② 台車に一定加速度を印加", "③ 台車に正弦波の加速度を印加"),
             "visual": ("① 台車固定・背景は静止", "② 背景を等速で動かす(台車は固定)", "③ 背景を正弦波で動かす(台車は固定)")}[mode]
    subs = {"cart": ("平衡点は 0(鉛直) → 0 を境にノイズでゆらゆら",
                     f"a = {A:.0f} m/s² → 慣性力で平衡点が後ろへずれ、新しい平衡点のまわりでゆらゆら",
                     f"a = {A:.0f}·cos(2π·{F_SIN} t) → 平衡点が加速度に合わせて前後に揺れ、振子もそれを追う"),
            "visual": ("平衡点は 0(鉛直) → 0 を境にノイズでゆらゆら",
                       f"背景速度 {VB:.0f} m/s → 平衡点が背景の動く向きへずれ、そのまわりでゆらゆら",
                       f"背景速度 {VB:.0f}·cos(2π·{F_SIN} t) → 平衡点が背景の動く向きに合わせて前後に揺れる")}[mode]

    def update(k):
        i = idx[k]; tk = t[i]; ph = 0 if tk < T1 else (1 if tk < T2 else 2)
        title.set_text(names[ph]); sub.set_text(subs[ph])
        bx, by = L * np.sin(th[i]), L * np.cos(th[i])
        rod.set_data([0, bx], [0, by]); bob.center = (bx, by)
        ex, ey = L * np.sin(th_eq[i]) * 1.12, L * np.cos(th_eq[i]) * 1.12
        eq_line.set_data([0, ex], [0, ey])
        eq_txt.set_position((ex - 0.04 if ex < 0 else ex + 0.04, ey + 0.06)); eq_txt.set_ha("right" if ex < 0 else "left")
        eq_txt.set_text("平衡点 = 0" if ph == 0 else "平衡点")
        r = u[i] / amp
        if mode == "cart":
            for j, tk_ in enumerate(ticks):
                xs = (np.floor(pos[i] / 0.5) + j - 14) * 0.5 - pos[i]; tk_.set_data([xs, xs], [-0.22, -0.28])
            arr.set_positions((0, -0.1), (0.5 * r, -0.1)); arr_txt.set_text("" if ph == 0 else f"加速度 a = {u[i]:+.1f} m/s²   (台車速度 {vel[i]:.1f} m/s)")
            if abs(r) > 0.15:
                inert.set_positions((bx, by), (bx - 0.55 * r, by)); inert_txt.set_position((bx - 0.55 * r * 1.0, by - 0.14)); inert_txt.set_text("慣性力 −ma")
            else:
                inert.set_positions((0, 0), (0, 0)); inert_txt.set_text("")
        else:
            for j, p in enumerate(poles):
                xs = ((j * 0.8 + off[i] + 4.8) % 9.6) - 4.8; p.set_data([xs, xs], [-0.2, 1.45])
            arr.set_positions((0, 1.7), (0.6 * r, 1.7)); arr_txt.set_position((0, 1.55))
            arr_txt.set_text("" if ph == 0 else f"背景の速度 v = {u[i]:+.2f} m/s (右向き+)")
            arr_txt.set_color("#176a78")
        trace.set_data(t[:i:5], d[:i:5]); cur.set_data([tk], [d[i]])

    writer = FFMpegWriter(fps=FPS, bitrate=4000, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    with writer.saving(fig, str(out), 100):
        for k in range(len(fr)):
            update(k); writer.grab_frame()
    print("saved", out)
    plt.close(fig)


if __name__ == "__main__":
    run("cart", HERE / "equilibrium_shift_sine.mp4")
    # visual版は equilibrium_movie3.py(地面に立つ倒立振子+VR)に置き換え

