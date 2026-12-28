"""視覚刺激版(台車なし・地面に立つ人): 背景速度 u の入力波形を、台車の加速度 a(t) の波形(静止→一定→正弦波)と同じ形・同じ時間割にそろえる。
  u(t) = VB·a(t)/A : 0〜6 s 静止 / 6〜12 s 一定(右向き VB) / 12〜24 s 正弦波 cos(2π·0.25·(t−12))·VB   (24 s)
  平衡点 z = H(s)·u (遅れ τ・むだ時間 Td・ゲイン K は eq_model.py)。重心 θ = G·z + ノイズ。
出力: 5_visual_illustration.mp4 / 6_visual_waveform.mp4 (2本を並べると同期)"""
from pathlib import Path
import numpy as np
from scipy import signal
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.animation import FFMpegWriter
import eq_model as em
import equilibrium_movie4 as m4

HERE = Path(__file__).resolve().parent
PURPLE = "#9b5de5"
T1, T2, TE, FS, DT, FPS = 6.0, 12.0, 24.0, 0.25, 0.002, 25
VB = em.VB

t = np.arange(0, TE, DT)
s = np.clip((t - T1) / 0.6, 0, 1); s = s * s * (3 - 2 * s)
u = np.where(t < T2, VB * s, VB * np.cos(2 * np.pi * FS * (t - T2)))          # 台車の加速度波形と同じ形
nd = int(round(em.TD / DT)); ud = np.r_[np.zeros(nd), u[:len(u) - nd]]
lsim = lambda num, den, x: signal.lsim(signal.TransferFunction(num, den), x, t)[1]
zA = lsim([em.K], [em.TAU, 1], ud)
th_det = lsim([em.WN_A**2], [1, 2 * em.ZETA_A * em.WN_A, em.WN_A**2], zA)
rng = np.random.default_rng(3); sig = np.deg2rad(30.0); n = np.zeros_like(t); om = 0.0
for i in range(1, len(t)):
    om += (-em.WN_A**2 * n[i-1] - 2 * em.ZETA_A * em.WN_A * om + sig * rng.standard_normal() / np.sqrt(DT)) * DT; n[i] = n[i-1] + om * DT
th = th_det + n
off = np.cumsum(u) * DT * 1.2
fr = np.arange(0, TE, 1 / FPS); idx = (fr / DT).astype(int)
cm = m4.cm
names = ("① 背景(白点群)は静止", "② 背景を等速で動かす", f"③ 背景を正弦波で動かす({FS} Hz)")
ph = lambda tk: 0 if tk < T1 else 1 if tk < T2 else 2


def write(out, fig, update):
    w = FFMpegWriter(fps=FPS, bitrate=4000, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    with w.saving(fig, str(out), 100):
        for k in range(len(fr)): update(k); w.grab_frame()
    plt.close(fig); print("saved", out)


def illustration():
    fig = plt.figure(figsize=(12.8, 5.6), dpi=100); ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    sc = m4.Scene(ax, 2.2, PURPLE)
    title = ax.text(-2.15, 2.38, "", fontsize=19, fontweight="bold", va="top")
    ax.text(2.15, 2.38, "前 →", ha="right", va="top", fontsize=13, color="#555")
    arr = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>", mutation_scale=22, color="#176a78", lw=4); ax.add_patch(arr)
    txt = ax.text(0, -0.42, "", color="#176a78", fontsize=13, ha="center", fontweight="bold")
    def update(k):
        i = idx[k]; p = ph(t[i]); title.set_text(names[p])
        sc.update(th[i], zA[i], off[i], "平衡点＝目標重心変位(観測できない)")
        arr.set_positions((0, -0.22), (0.6 * u[i] / VB, -0.22)); txt.set_text("" if p == 0 else f"背景(白点群)の速度 u = {u[i]:+.2f} m/s (右向き+)")
    write(HERE / "5_visual_illustration.mp4", fig, update)


def waveform():
    fig = plt.figure(figsize=(12.8, 5.6), dpi=100)
    a1 = fig.add_axes([0.08, 0.57, 0.89, 0.33]); a2 = fig.add_axes([0.08, 0.11, 0.89, 0.33], sharex=a1)
    for a in (a1, a2):
        a.set_xlim(0, TE); a.axhline(0, color="#999", lw=1, ls=":")
        for lo, hi, c in ((0, T1, "#176a78"), (T1, T2, "#d44c17"), (T2, TE, "#7b5ea7")): a.axvspan(lo, hi, color=c, alpha=0.08)
    a1.set_ylim(-1.5, 1.5); a1.set_ylabel("背景の速度 u\n[m/s](右向き+)", fontsize=11); plt.setp(a1.get_xticklabels(), visible=False)
    a2.set_ylim(-45, 45); a2.set_ylabel("重心変位 d [cm]\n(前が+)", fontsize=11); a2.set_xlabel("時間 [s]", fontsize=11)
    for x, lab in ((T1 / 2, "① 静止"), ((T1 + T2) / 2, "② 一定速度"), ((T2 + TE) / 2, "③ 正弦波")): a1.text(x, 1.65, lab, ha="center", fontsize=13, fontweight="bold")
    la, = a1.plot([], [], color="#176a78", lw=2.5); ca, = a1.plot([], [], "o", color="#176a78")
    a2.plot(t[::10], cm(zA)[::10], color=PURPLE, lw=2.4, ls="--", label="平衡点＝目標重心変位 z=H·u(観測できない)")
    ld, = a2.plot([], [], color="#000000", lw=1.4, label="実測の重心変位")
    cd, = a2.plot([], [], "o", color="#e02020", mec="#222"); v1 = a1.axvline(0, color="#555", lw=1); v2 = a2.axvline(0, color="#555", lw=1)
    a2.legend(loc="upper left", fontsize=10, ncol=2)
    d = cm(th)
    def update(k):
        i = idx[k]; la.set_data(t[:i:5], u[:i:5]); ca.set_data([t[i]], [u[i]]); ld.set_data(t[:i:5], d[:i:5])
        cd.set_data([t[i]], [d[i]]); v1.set_xdata([t[i]]); v2.set_xdata([t[i]])
    write(HERE / "6_visual_waveform.mp4", fig, update)


if __name__ == "__main__":
    h = em.H_freq(FS) / em.K
    print("0.25Hz: |H|=%.2f, phase=%.0f deg" % (abs(h), np.degrees(np.angle(h))))
    illustration(); waveform()
