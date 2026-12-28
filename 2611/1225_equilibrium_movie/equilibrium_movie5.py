"""台車版(静止→一定加速度→正弦波加速度)を「イラストのみ」と「波形のみ(上段に加速度波形)」の別動画にする。
モデル・パラメータは equilibrium_movie2.py の build('cart') と同じ(同じ乱数・同じ時間軸なので2本を並べると同期する)。"""
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch
import imageio_ffmpeg
from equilibrium_movie2 import build, A, L, T1, T2, T_END, FPS, F_SIN

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
HERE = Path(__file__).resolve().parent
t, acc, th_eq, th = build("cart")
vel = np.cumsum(acc) * 0.002; pos = np.cumsum(vel) * 0.002
fr = np.arange(0, T_END, 1 / FPS); idx = (fr * 500).astype(int)
LC = 0.6                                   # 重心(COM)の高さ
d = LC * np.sin(th) * 100; deq = LC * np.sin(th_eq) * 100
names = ("① 台車は静止", "② 台車に一定加速度を印加", "③ 台車に正弦波の加速度を印加")
subs = ("平衡点は 0(鉛直) → 0 を境にノイズでゆらゆら",
        f"a = {A:.0f} m/s² → 慣性力で平衡点が後ろへずれ、新しい平衡点のまわりでゆらゆら",
        f"a = {A:.0f}·cos(2π·{F_SIN} t) → 平衡点が加速度に合わせて前後に揺れ、振子もそれを追う")
phase = lambda tk: 0 if tk < T1 else 1 if tk < T2 else 2


def write(out, fig, update):
    w = FFMpegWriter(fps=FPS, bitrate=4000, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    with w.saving(fig, str(out), 100):
        for k in range(len(fr)):
            update(k); w.grab_frame()
    plt.close(fig); print("saved", out)


def illustration():
    fig = plt.figure(figsize=(12.8, 5.6), dpi=100); ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-0.5, 2.05); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((-5, -0.22), 10, 0.02, color="#888"))
    ticks = [ax.plot([], [], color="#888", lw=1.5)[0] for _ in range(30)]
    ax.add_patch(Rectangle((-0.35, -0.2), 0.7, 0.2, color="#176a78", zorder=3))
    for wx in (-0.2, 0.2): ax.add_patch(Circle((wx, -0.2), 0.06, color="#333", zorder=4))
    ax.plot([0, 0], [0, 1.15], "--", color="#999", lw=1.5, zorder=1)
    ax.text(-0.04, 1.3, "θ = 0 (鉛直)", ha="right", color="#777", fontsize=12)
    eq_line, = ax.plot([], [], "--", color="#d44c17", lw=2.5, zorder=2)
    eq_txt = ax.text(0, 1.2, "", color="#d44c17", fontsize=14, fontweight="bold")
    rod, = ax.plot([], [], color="#222", lw=5, zorder=5, solid_capstyle="round")
    head = Circle((0, L), 0.09, color="#111111", zorder=6); ax.add_patch(head)                      # 人のデフォルメ(頭): 黒
    bob = Circle((0, LC), 0.05, color="#e02020", ec="#fff", lw=1.2, zorder=8); ax.add_patch(bob)   # 重心: 赤
    inert_ln, = ax.plot([], [], ":", color="#c0392b", lw=1.5, zorder=4)                            # 慣性力の作用線(重心を通る水平線)
    grav_ln, = ax.plot([], [], ":", color="#2a6fd0", lw=1.5, zorder=4)                             # 重力の作用線(重心を通る鉛直線)
    grav = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>", mutation_scale=22, color="#2a6fd0", lw=3, zorder=7); ax.add_patch(grav)
    grav_txt = ax.text(0, 0, "重力 mg", color="#2a6fd0", fontsize=13, ha="right")
    arr = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>", mutation_scale=22, color="#176a78", lw=4, zorder=7); ax.add_patch(arr)
    arr_txt = ax.text(0, -0.4, "", color="#176a78", fontsize=14, ha="center", fontweight="bold")
    inert = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>", mutation_scale=22, color="#c0392b", lw=3, zorder=7); ax.add_patch(inert)
    inert_txt = ax.text(0, 0, "", color="#c0392b", fontsize=13, ha="center")
    title = ax.text(-2.15, 2.03, "", fontsize=19, fontweight="bold", va="top"); sub = ax.text(-2.15, 1.85, "", fontsize=13.5, va="top", color="#333")
    ax.text(2.15, 2.03, "前 →", ha="right", va="top", fontsize=13, color="#555")

    def update(k):
        i = idx[k]; ph = phase(t[i]); title.set_text(names[ph]); sub.set_text(subs[ph])
        for j, tk in enumerate(ticks):
            xs = (np.floor(pos[i] / 0.5) + j - 14) * 0.5 - pos[i]; tk.set_data([xs, xs], [-0.22, -0.28])
        bx, by = LC * np.sin(th[i]), LC * np.cos(th[i]); rod.set_data([0, L * np.sin(th[i])], [0, L * np.cos(th[i])]); bob.center = (bx, by); head.center = (L * np.sin(th[i]), L * np.cos(th[i]))
        grav_ln.set_data([bx, bx], [by, 0]); grav.set_positions((bx, by), (bx, by - 0.42)); grav_txt.set_position((bx - 0.07, by - 0.36))
        ex, ey = L * np.sin(th_eq[i]) * 1.12, L * np.cos(th_eq[i]) * 1.12; eq_line.set_data([0, ex], [0, ey])
        eq_txt.set_position((ex - 0.04 if ex < 0 else ex + 0.04, ey + 0.06)); eq_txt.set_ha("right" if ex < 0 else "left")
        eq_txt.set_text("平衡点＝目標重心変位")
        r = acc[i] / A; arr.set_positions((0, -0.1), (0.5 * r, -0.1))
        arr_txt.set_text("" if ph == 0 else f"加速度 a = {acc[i]:+.1f} m/s²   (台車速度 {vel[i]:.1f} m/s)")
        if abs(r) > 0.15:
            inert.set_positions((bx, by), (bx - 0.55 * r, by)); inert_txt.set_position((bx - 0.55 * r, by + 0.07)); inert_txt.set_text("慣性力 −ma")
            inert_ln.set_data([bx - 1.4, bx + 1.4], [by, by])
        else:
            inert.set_positions((0, 0), (0, 0)); inert_txt.set_text(""); inert_ln.set_data([], [])
    write(HERE / "1_cart_illustration.mp4", fig, update)


def waveform():
    fig = plt.figure(figsize=(12.8, 5.6), dpi=100)
    a1 = fig.add_axes([0.08, 0.57, 0.89, 0.33]); a2 = fig.add_axes([0.08, 0.11, 0.89, 0.33], sharex=a1)
    for a in (a1, a2):
        a.set_xlim(0, T_END); a.axhline(0, color="#999", lw=1, ls=":")
        for lo, hi, c in ((0, T1, "#176a78"), (T1, T2, "#d44c17"), (T2, T_END, "#7b5ea7")): a.axvspan(lo, hi, color=c, alpha=0.08)
    a1.set_ylim(-3, 3); a1.set_ylabel("台車の加速度 a\n[m/s²]", fontsize=11); plt.setp(a1.get_xticklabels(), visible=False)
    a2.set_ylim(-45, 45); a2.set_ylabel("重心変位 d [cm]\n(台車に対し前が+)", fontsize=11); a2.set_xlabel("時間 [s]", fontsize=11)
    for x, lab in ((T1 / 2, "① 静止"), ((T1 + T2) / 2, "② 一定加速度"), ((T2 + T_END) / 2, "③ 正弦波加速度")): a1.text(x, 3.25, lab, ha="center", fontsize=13, fontweight="bold")
    la, = a1.plot([], [], color="#176a78", lw=2.5); ca, = a1.plot([], [], "o", color="#176a78")
    a2.plot(t[::10], deq[::10], "--", color="#d44c17", lw=2, label="平衡点＝目標重心変位")
    ld, = a2.plot([], [], color="#222", lw=1.3, label="重心変位(ノイズ入り)"); cd, = a2.plot([], [], "o", color="#e02020", mec="#222")
    vl1 = a1.axvline(0, color="#555", lw=1); vl2 = a2.axvline(0, color="#555", lw=1); a2.legend(loc="upper left", fontsize=10, ncol=2)

    def update(k):
        i = idx[k]; la.set_data(t[:i:5], acc[:i:5]); ca.set_data([t[i]], [acc[i]]); ld.set_data(t[:i:5], d[:i:5]); cd.set_data([t[i]], [d[i]])
        vl1.set_xdata([t[i]]); vl2.set_xdata([t[i]])
    write(HERE / "2_cart_waveform.mp4", fig, update)


if __name__ == "__main__":
    illustration(); waveform()
