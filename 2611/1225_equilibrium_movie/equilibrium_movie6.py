"""台車版と同じ加速度入力のとき、台車上の人から見た「景色(黒背景+白点群)の相対速度 −Ẋs」による平衡点の移動(視覚の影響のみを分離)。
  左スライドの動画(equilibrium_cart_*.mp4)と同じ24 s・同じ加速度 a(t): 静止 → 一定加速度 → 正弦波加速度。
  景色速度 u = −Ẋs = −∫a dt。平衡点 z = H(s)·u (遅れ τ・むだ時間 Td, ゲイン KV)。景色が動く向きへ平衡点がずれる。
  KV は図示用(実際の台車速度は12 m/sまで上がるので 1°/(m/s) と小さく置いた)。慣性力による平衡点(灰点線)は比較用の参考。
出力: 3_cart_visual_illustration.mp4 / 4_cart_visual_waveform.mp4"""
from pathlib import Path
import numpy as np
from scipy import signal
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Rectangle, Circle, Polygon, FancyArrowPatch
import matplotlib.patheffects as pe
import imageio_ffmpeg
import eq_model as em

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
HERE = Path(__file__).resolve().parent
G, A, T1, T2, TE, FS, L, FPS, DT = 9.81, 2.0, 6.0, 12.0, 24.0, 0.25, 1.0, 25, 0.002
KV = np.deg2rad(1.0)            # rad / (m/s)

t = np.arange(0, TE, DT)
s = np.clip((t - T1) / 0.6, 0, 1); s = s * s * (3 - 2 * s)
acc = np.where(t < T2, A * s, A * np.cos(2 * np.pi * FS * (t - T2)))
vel = np.cumsum(acc) * DT                         # 台車速度 Ẋs
u = -vel                                          # 景色の相対速度 −Ẋs(左向きが−)
nd = int(round(em.TD / DT)); ud = np.r_[np.zeros(nd), u[:len(u) - nd]]
lsim = lambda num, den, x: signal.lsim(signal.TransferFunction(num, den), x, t)[1]
z = lsim([KV], [em.TAU, 1], ud)                   # 視覚による平衡点
z_in = -np.arctan(acc / G)                        # 参考: 慣性力による平衡点
th_det = lsim([em.WN_A**2], [1, 2 * em.ZETA_A * em.WN_A, em.WN_A**2], z)
rng = np.random.default_rng(3); sig = np.deg2rad(30.0); n = np.zeros_like(t); om = 0.0
for i in range(1, len(t)):
    om += (-em.WN_A**2 * n[i-1] - 2 * em.ZETA_A * em.WN_A * om + sig * rng.standard_normal() / np.sqrt(DT)) * DT; n[i] = n[i-1] + om * DT
th = th_det + n
off = np.cumsum(u) * DT * 0.12                    # 点群の表示ずれ(1 m/s = 0.12 単位/s)
fr = np.arange(0, TE, 1 / FPS); idx = (fr / DT).astype(int)
LC = 0.6                                   # 重心(COM)の高さ
cm = lambda a: LC * np.sin(a) * 100
names = ("① 台車は静止(景色も静止)", "② 台車が加速 → 景色が後ろへ流れる速さが増していく", "③ 加速度が正弦波 → 景色の速度は大きな値のまま小さく揺れる")
subs = ("平衡点は 0(鉛直)", "z は景色の速度に比例し遅れて追従 → 速度に比例して平衡点が後ろへじわじわ移動(加速度の瞬間には反応しない)",
        "景色速度 −Ẋs ≈ −12 m/s ± 1.3 → 平衡点は大きくずれたまま、わずかに揺れる")
phase = lambda tk: 0 if tk < T1 else 1 if tk < T2 else 2


def write(out, fig, update):
    w = FFMpegWriter(fps=FPS, bitrate=4000, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    with w.saving(fig, str(out), 100):
        for k in range(len(fr)): update(k); w.grab_frame()
    plt.close(fig); print("saved", out)


def illustration():
    fig = plt.figure(figsize=(12.8, 5.6), dpi=100); ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-0.5, 2.15); ax.set_aspect("equal"); ax.axis("off")
    r2 = np.random.default_rng(7); W = 5.0; dx0 = r2.uniform(-W / 2, W / 2, 130); dy = r2.uniform(0.0, 1.75, 130)
    ax.add_patch(Rectangle((-2.2, -0.22), 4.4, 2.02, color="black", zorder=0))
    dots = ax.scatter(dx0, dy, s=r2.uniform(3, 13, 130), c="white", zorder=1, linewidths=0)
    ax.text(-2.15, 1.7, "VR内の映像(台車上から見た景色): 黒背景＋白点群", color="#ddd", fontsize=11, zorder=9)
    ax.add_patch(Rectangle((-0.5, -0.2), 1.0, 0.2, color="#176a78", zorder=3))
    for wx in (-0.28, 0.28): ax.add_patch(Circle((wx, -0.2), 0.06, color="#ddd", zorder=4))
    ax.plot([0, 0], [0, 1.4], "--", color="#888", lw=1.5, zorder=2)
    ax.text(hw := 2.1, 0.12, "灰破線: θ = 0 (鉛直)", ha="right", color="#bbb", fontsize=11, zorder=9)
    eq, = ax.plot([], [], "--", color="#9b5de5", lw=2.8, zorder=3); eqt = ax.text(0, 1.5, "", color="#9b5de5", fontsize=13, fontweight="bold", zorder=9)
    rod, = ax.plot([], [], color="#111111", lw=7, zorder=5, solid_capstyle="round", path_effects=[pe.Stroke(linewidth=10.5, foreground="#ffffff"), pe.Normal()])
    com = Circle((0, LC), 0.05, color="#e02020", ec="#fff", lw=1.5, zorder=7); ax.add_patch(com)
    head = Circle((0, 0), 0.13, color="#111111", ec="#ffffff", lw=1.8, zorder=6); ax.add_patch(head)
    strap = Polygon([[0, 0]] * 4, color="#999999", zorder=7); ax.add_patch(strap)
    hmd = Polygon([[0, 0]] * 4, fc="#555555", ec="#eeeeee", lw=1.5, zorder=8); ax.add_patch(hmd)
    lens = Circle((0, 0), 0.025, color="#6ad", zorder=9); ax.add_patch(lens)
    arr = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>", mutation_scale=22, color="#6ad", lw=4, zorder=7); ax.add_patch(arr)
    arrt = ax.text(0, -0.4, "", color="#176a78", fontsize=14, ha="center", fontweight="bold")
    title = ax.text(-2.15, 2.12, "", fontsize=19, fontweight="bold", va="top"); sub = ax.text(-2.15, 1.96, "", fontsize=12, va="top", color="#333")
    P = lambda a, uu, w: np.array([uu * np.sin(a) + w * np.cos(a), uu * np.cos(a) - w * np.sin(a)])

    def update(k):
        i = idx[k]; ph = phase(t[i]); title.set_text(names[ph]); sub.set_text(subs[ph]); a = th[i]; UH = L + 0.24
        dots.set_offsets(np.c_[((dx0 + off[i] + W / 2) % W) - W / 2, dy])
        e = P(a, UH - 0.1, 0); rod.set_data([0, e[0]], [0, e[1]]); com.center = tuple(P(a, LC, 0)); head.center = tuple(P(a, UH, 0))
        hmd.set_xy([P(a, UH + 0.08, 0.04), P(a, UH + 0.08, 0.3), P(a, UH - 0.07, 0.3), P(a, UH - 0.07, 0.04)])
        strap.set_xy([P(a, UH + 0.02, 0.02), P(a, UH + 0.02, -0.1), P(a, UH - 0.02, -0.1), P(a, UH - 0.02, 0.02)]); lens.center = tuple(P(a, UH + 0.005, 0.31))
        ex, ey = np.sin(z[i]) * 1.45, np.cos(z[i]) * 1.45; eq.set_data([0, ex], [0, ey])
        eqt.set_position((ex - 0.04 if ex < 0 else ex + 0.04, ey + 0.04)); eqt.set_ha("right" if ex < 0 else "left"); eqt.set_text("平衡点＝目標重心変位(観測できない)")
        r = np.clip(u[i] / 12, -1, 1); arr.set_positions((0, 1.62), (1.2 * r, 1.62)) if abs(u[i]) > 0.05 else arr.set_positions((0, 0), (0, 0))
        arrt.set_text("" if ph == 0 else f"景色の速度 −Ẋs = {u[i]:+.1f} m/s (左向きが−)"); arrt.set_color("#176a78")
    write(HERE / "3_cart_visual_illustration.mp4", fig, update)


def waveform():
    fig = plt.figure(figsize=(12.8, 5.6), dpi=100)
    a1 = fig.add_axes([0.08, 0.57, 0.89, 0.33]); a2 = fig.add_axes([0.08, 0.11, 0.89, 0.33], sharex=a1)
    for a in (a1, a2):
        a.set_xlim(0, TE); a.axhline(0, color="#999", lw=1, ls=":")
        for lo, hi, c in ((0, T1, "#176a78"), (T1, T2, "#d44c17"), (T2, TE, "#7b5ea7")): a.axvspan(lo, hi, color=c, alpha=0.08)
    a1.set_ylim(-17, 3); a1.set_ylabel("景色の速度 −Ẋs\n[m/s]", fontsize=11); plt.setp(a1.get_xticklabels(), visible=False)
    a2.set_ylim(-45, 45); a2.set_ylabel("重心変位 d [cm]\n(台車に対し前が+)", fontsize=11); a2.set_xlabel("時間 [s]", fontsize=11)
    for x, lab in ((T1 / 2, "① 静止"), ((T1 + T2) / 2, "② 一定加速度"), ((T2 + TE) / 2, "③ 正弦波加速度")): a1.text(x, 3.4, lab, ha="center", fontsize=13, fontweight="bold")
    la, = a1.plot([], [], color="#176a78", lw=2.5); ca, = a1.plot([], [], "o", color="#176a78")
    a2.plot(t[::10], cm(z)[::10], "--", color="#9b5de5", lw=2.4, label="視覚による平衡点＝目標重心変位 z=H·(−Ẋs)(観測できない)")
    ld, = a2.plot([], [], color="#000000", lw=1.4, label="実測の重心変位"); cd, = a2.plot([], [], "o", color="#e02020", mec="#222")
    v1 = a1.axvline(0, color="#555", lw=1); v2 = a2.axvline(0, color="#555", lw=1); a2.legend(loc="lower left", fontsize=10, ncol=2)
    d = cm(th)
    def update(k):
        i = idx[k]; la.set_data(t[:i:5], u[:i:5]); ca.set_data([t[i]], [u[i]]); ld.set_data(t[:i:5], d[:i:5]); cd.set_data([t[i]], [d[i]]); v1.set_xdata([t[i]]); v2.set_xdata([t[i]])
    write(HERE / "4_cart_visual_waveform.mp4", fig, update)


if __name__ == "__main__":
    print("z(12s)=%.1f deg, z(24s)=%.1f deg" % (np.degrees(z[int(12 / DT)]), np.degrees(z[-1])))
    illustration(); waveform()
