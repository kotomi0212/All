"""視覚刺激の動画(現実に近づけた版): 平衡点 z = H(s)u に時定数・遅れがあり、ゲイン/位相が周波数で変わる。
 equilibrium_shift_visual_lag.mp4 : 背景 静止→等速→正弦0.1Hz→正弦0.4Hz。真の平衡点(見えない)と、動揺だけから求めた平衡点の食い違いを表示
 equilibrium_shift_ambiguity.mp4  : 同じ重心動揺でも 世界A/世界B で平衡点が違う(動揺から平衡点は決まらない)
モデル・パラメータは eq_model.py。"""
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Rectangle, Circle, Polygon
import matplotlib.patheffects as pe
import imageio_ffmpeg
from eq_model import *

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
HERE = Path(__file__).resolve().parent
FPS = 25
CA, CB = "#d44c17", "#7b5ea7"

R = simulate(); t = R["t"]; u = R["u"]
off = np.cumsum(u) * DT
fr = np.arange(0, T_END, 1 / FPS); idx = (fr / DT).astype(int)
LC = 0.6                                   # 重心(COM)の高さ
cm = lambda a: LC * np.sin(a) * 100
rng = np.random.default_rng(7)


class Scene:
    """黒背景+白点群を見る、地面に立つ倒立振子(頭にVR)。"""
    def __init__(self, ax, hw, eq_color, W=5.0, N=140, label_vr=True):
        self.ax, self.hw, self.W, self.ec = ax, hw, W, eq_color
        self.dx0 = rng.uniform(-W / 2, W / 2, N); self.dy = rng.uniform(0.05, 1.75, N); dsz = rng.uniform(3, 14, N)
        ax.set_xlim(-hw, hw); ax.set_ylim(-0.5, 2.4); ax.set_aspect("equal"); ax.axis("off")
        ax.add_patch(Rectangle((-hw, 0), 2 * hw, 1.8, color="black", zorder=0))
        self.dots = ax.scatter(self.dx0, self.dy, s=dsz, c="white", zorder=1, linewidths=0)
        ax.add_patch(Rectangle((-hw, -0.04), 2 * hw, 0.04, color="#888", zorder=2))
        ax.add_patch(Rectangle((-0.12, 0), 0.34, 0.05, fc="#111111", ec="#ffffff", lw=1.2, zorder=4)); ax.add_patch(Circle((0, 0), 0.035, color="#fff", zorder=6))
        ax.plot([0, 0], [0, 1.4], "--", color="#888", lw=1.5, zorder=2)
        ax.text(hw - 0.05, 0.12, "灰破線: θ = 0 (鉛直)", ha="right", color="#bbb", fontsize=11, zorder=9)
        self.eq, = ax.plot([], [], "--", color=eq_color, lw=2.8, zorder=3)
        self.eqt = ax.text(0, 1.5, "", color=eq_color, fontsize=13, fontweight="bold", zorder=9)
        self.rod, = ax.plot([], [], color="#111111", lw=7, zorder=5, solid_capstyle="round", path_effects=[pe.Stroke(linewidth=10.5, foreground="#ffffff"), pe.Normal()])
        self.com = Circle((0, LC), 0.05, color="#e02020", ec="#fff", lw=1.5, zorder=7); ax.add_patch(self.com)
        self.head = Circle((0, 0), 0.13, color="#111111", ec="#ffffff", lw=1.8, zorder=6); ax.add_patch(self.head)
        self.strap = Polygon([[0, 0]] * 4, color="#999999", zorder=7); ax.add_patch(self.strap)
        self.hmd = Polygon([[0, 0]] * 4, fc="#555555", ec="#eeeeee", lw=1.5, zorder=8); ax.add_patch(self.hmd)
        self.lens = Circle((0, 0), 0.025, color="#6ad", zorder=9); ax.add_patch(self.lens)
        if label_vr: ax.text(-hw + 0.05, 1.72, "VR内の映像: 黒背景＋白点群", color="#ddd", fontsize=11, va="center", zorder=9)

    @staticmethod
    def P(a, uu, w): return np.array([uu * np.sin(a) + w * np.cos(a), uu * np.cos(a) - w * np.sin(a)])

    def update(self, a, z, offset, eq_label):
        P = self.P; UH = L + 0.24
        self.dots.set_offsets(np.c_[((self.dx0 + offset + self.W / 2) % self.W) - self.W / 2, self.dy])
        e = P(a, UH - 0.1, 0); self.rod.set_data([0, e[0]], [0, e[1]])
        self.com.center = tuple(P(a, LC, 0)); self.head.center = tuple(P(a, UH, 0))
        self.hmd.set_xy([P(a, UH + 0.08, 0.04), P(a, UH + 0.08, 0.3), P(a, UH - 0.07, 0.3), P(a, UH - 0.07, 0.04)])
        self.strap.set_xy([P(a, UH + 0.02, 0.02), P(a, UH + 0.02, -0.1), P(a, UH - 0.02, -0.1), P(a, UH - 0.02, 0.02)])
        self.lens.center = tuple(P(a, UH + 0.005, 0.31))
        ex, ey = np.sin(z) * 1.45, np.cos(z) * 1.45
        self.eq.set_data([0, ex], [0, ey]); self.eqt.set_position((ex - 0.04 if ex < 0 else ex + 0.04, ey + 0.04))
        self.eqt.set_ha("right" if ex < 0 else "left"); self.eqt.set_text(eq_label)


def phase_of(tk): return 0 if tk < T1 else 1 if tk < T2 else 2 if tk < T3 else 3


def write(out, setup, update):
    fig = setup()
    writer = FFMpegWriter(fps=FPS, bitrate=4500, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    with writer.saving(fig, str(out), 100):
        for k in range(len(fr)):
            update(k); writer.grab_frame()
    plt.close(fig); print("saved", out)


def shade(axt):
    for a, b, c in ((0, T1, "#176a78"), (T1, T2, "#d44c17"), (T2, T3, "#7b5ea7"), (T3, T_END, "#2a6fd0")): axt.axvspan(a, b, color=c, alpha=0.08)


# ---------------- 動画1: 遅れ・周波数依存あり ----------------
def video_lag():
    th = R["th"]; zA = R["zA"]; ma = causal_ma(th, 1.5)
    h1 = H_freq(F1) / K; h2 = H_freq(F2) / K
    names = ("① 背景(白点群)は静止", "② 背景を等速で動かす", f"③ 背景を正弦波で動かす({F1} Hz)", f"④ 背景を正弦波で動かす({F2} Hz)")
    subs = ("z = 0。0を境にノイズでゆらゆら",
            f"u が一定でも z は一気には動かない: 時定数 τ={TAU}s + 遅れ {TD}s で徐々に移動(灰=即応の仮定とのズレ)",
            f"|H|={abs(h1):.2f}, ∠H={np.degrees(np.angle(h1)):.0f}° → z は入力より小さく遅れる",
            f"|H|={abs(h2):.2f}, ∠H={np.degrees(np.angle(h2)):.0f}° → 周波数が上がるほどゲイン低下・遅れ増大。動揺の移動平均では z が描けない")
    S = {}
    def setup():
        fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
        ax = fig.add_axes([0.04, 0.37, 0.92, 0.56]); S["axt"] = axt = fig.add_axes([0.08, 0.07, 0.88, 0.24])
        S["sc"] = Scene(ax, 2.2, CA)
        S["title"] = ax.text(-2.15, 2.38, "", fontsize=19, fontweight="bold", va="top"); S["sub"] = ax.text(-2.15, 2.14, "", fontsize=12.5, va="top", color="#333")
        ax.text(2.15, 2.38, "前 →", ha="right", va="top", fontsize=13, color="#555")
        S["txt"] = ax.text(0, -0.28, "", color="#176a78", fontsize=13, ha="center", fontweight="bold")
        axt.set_xlim(0, T_END); axt.set_ylim(-48, 48); axt.axhline(0, color="#999", lw=1, ls=":"); shade(axt)
        axt.set_ylabel("重心変位換算 [cm]\n(前が+)", fontsize=10); axt.set_xlabel("時間 [s]", fontsize=11)
        axt.plot(t[::10], cm(K * u)[::10], color="#aaa", lw=2, ls="--", label="即応を仮定した平衡点 K·u")
        axt.plot(t[::10], cm(zA)[::10], color=CA, lw=2.2, ls="--", label="平衡点＝目標重心変位 z=H·u(観測できない)")
        S["tr"], = axt.plot([], [], color="#222", lw=1.2, label="観測できる重心動揺")
        S["ma"], = axt.plot([], [], color="#2a6fd0", lw=2, label="動揺だけから求めた平衡点(1.5 s移動平均)")
        S["cur"], = axt.plot([], [], "o", color="#e02020", mec="#222")
        axt.legend(loc="upper left", fontsize=8.5, ncol=2); return fig
    def update(k):
        i = idx[k]; ph = phase_of(t[i]); sc = S["sc"]
        S["title"].set_text(names[ph]); S["sub"].set_text(subs[ph])
        sc.update(th[i], zA[i], off[i], "平衡点＝目標重心変位(観測できない)")
        S["txt"].set_text("" if ph == 0 else f"背景(白点群)の速度 u = {u[i]:+.2f} m/s (右向き+)")
        S["tr"].set_data(t[:i:5], cm(th)[:i:5]); S["ma"].set_data(t[:i:5], cm(ma)[:i:5]); S["cur"].set_data([t[i]], [cm(th[i])])
    write(HERE / "equilibrium_shift_visual_lag.mp4", setup, update)


# ---------------- 動画2: 同じ動揺・別の平衡点 ----------------
def video_ambiguity():
    th = R["th"]; zA, zB = R["zA"], R["zB"]
    names = ("① 背景は静止", "② 背景を等速で動かす", f"③ 正弦波 {F1} Hz", f"④ 正弦波 {F2} Hz")
    S = {}
    def setup():
        fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
        axA = fig.add_axes([0.01, 0.37, 0.48, 0.46]); axB = fig.add_axes([0.51, 0.37, 0.48, 0.46]); S["axt"] = axt = fig.add_axes([0.08, 0.07, 0.88, 0.24])
        S["A"] = Scene(axA, 1.6, CA, label_vr=False); S["B"] = Scene(axB, 1.6, CB, label_vr=False)
        fig.text(0.02, 0.965, "同じ重心動揺でも、平衡点は一意に決まらない", fontsize=19, fontweight="bold", va="top")
        S["ph"] = fig.text(0.02, 0.915, "", fontsize=14, va="top", color="#333")
        fig.text(0.02, 0.855, f"世界A: 体 G_A(0.6 Hz, ζ=0.35) / H_A(τ={TAU}s, 遅れ{TD}s)", fontsize=12.5, color=CA, fontweight="bold", va="top")
        fig.text(0.52, 0.855, "世界B: 体 G_B=G_A/(0.5s+1) / H_B=(0.5s+1)·H_A", fontsize=12.5, color=CB, fontweight="bold", va="top")
        axt.set_xlim(0, T_END); axt.set_ylim(-48, 48); axt.axhline(0, color="#999", lw=1, ls=":"); shade(axt)
        axt.set_ylabel("重心変位換算 [cm]\n(前が+)", fontsize=10); axt.set_xlabel("時間 [s]", fontsize=11)
        axt.plot(t[::10], cm(zA)[::10], color=CA, lw=2.2, ls="--", label="世界Aの平衡点＝目標重心変位 z_A(観測できない)")
        axt.plot(t[::10], cm(zB)[::10], color=CB, lw=2.2, ls="--", label="世界Bの平衡点＝目標重心変位 z_B(観測できない)")
        S["tr"], = axt.plot([], [], color="#222", lw=1.6, label="観測された重心動揺(A,Bで完全に同一)")
        S["cur"], = axt.plot([], [], "o", color="#e02020", mec="#222")
        axt.legend(loc="upper left", fontsize=9, ncol=3); return fig
    def update(k):
        i = idx[k]; ph = phase_of(t[i])
        S["ph"].set_text(names[ph] + f"    背景速度 u = {u[i]:+.2f} m/s    観測される揺れはA・Bとも同一 → 動揺から平衡点は描けない")
        S["A"].update(th[i], zA[i], off[i], "平衡点 z_A"); S["B"].update(R["thB"][i], zB[i], off[i], "平衡点 z_B")
        S["tr"].set_data(t[:i:5], cm(th)[:i:5]); S["cur"].set_data([t[i]], [cm(th[i])])
    write(HERE / "equilibrium_shift_ambiguity.mp4", setup, update)


if __name__ == "__main__":
    video_lag(); video_ambiguity()
