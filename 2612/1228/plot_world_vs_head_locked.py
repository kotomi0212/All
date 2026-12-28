"""空間固定(world-locked)と映像固定(head-locked)のVR視覚条件の概念図"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
from pathlib import Path

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
plt.rcParams["svg.fonttype"] = "none"
BLUE, ORANGE, GRAY = "#1f5fa8", "#d9650b", "#888888"
OUT = Path(__file__).parent

L, TH = 1.6, np.deg2rad(9)          # 身体長(図の都合で誇張した傾斜)
WALL_X = 2.6                         # シーン(木)までの距離
dx = L * np.sin(TH)                  # 頭の前方移動量

def person(ax, theta, color, alpha=1.0, lw=3):
    hx, hy = L*np.sin(theta), L*np.cos(theta)
    ax.plot([0, hx], [0, hy], color=color, lw=lw, alpha=alpha, solid_capstyle="round")
    ax.add_patch(Circle((hx, hy+0.13), 0.13, fc="white", ec=color, lw=lw*0.7, alpha=alpha))
    ax.add_patch(Rectangle((hx+0.02, hy+0.09), 0.17, 0.09, fc=color, ec=color, alpha=alpha*0.9))  # HMD
    ax.plot([-0.25, 0.25], [0, 0], color="k", lw=2)

def tree(ax, x, color, alpha=1.0, ls="-"):
    ax.plot([x, x], [0, 0.9], color=color, lw=4, alpha=alpha, ls=ls)
    ax.add_patch(Circle((x, 1.15), 0.28, fc="none", ec=color, lw=2.5, alpha=alpha, ls=ls))

def setup_top(ax, title, color):
    ax.set_xlim(-0.7, 3.4); ax.set_ylim(-0.15, 2.2); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=14, color=color, fontweight="bold", pad=10)

fig = plt.figure(figsize=(12, 8.6))
axs = np.empty((2, 2), dtype=object)
axs[0, 0] = fig.add_axes([0.03, 0.43, 0.45, 0.50]); axs[0, 1] = fig.add_axes([0.52, 0.43, 0.45, 0.50])
axs[1, 0] = fig.add_axes([0.03, 0.1, 0.45, 0.27]); axs[1, 1] = fig.add_axes([0.52, 0.1, 0.45, 0.27])

# ---------- 上段: 横から見た図 ----------
for col, (ax, name, color) in enumerate([
        (axs[0, 0], "空間固定(world-locked)  通常のVR・ゲイン1", BLUE),
        (axs[0, 1], "映像固定(head-locked)  ゲイン0", ORANGE)]):
    setup_top(ax, name, color)
    person(ax, 0, GRAY, 0.45, lw=2)       # t0(薄)
    person(ax, TH, color)                 # t1
    ax.annotate("", xy=(dx+0.05, 1.95), xytext=(0.0, 1.95),
                arrowprops=dict(arrowstyle="->", color=color, lw=2))
    ax.text(dx/2, 2.04, "頭が前方へ動く", ha="center", fontsize=10, color=color)
    ax.text(0.0, -0.12, "足首", ha="center", va="top", fontsize=9)
    if col == 0:
        tree(ax, WALL_X, BLUE)
        ax.text(WALL_X, 1.62, "シーンは世界に固定\n(動かない)", ha="center", fontsize=10, color=BLUE)
    else:
        tree(ax, WALL_X, GRAY, 0.4, "--")
        tree(ax, WALL_X+dx, ORANGE)
        ax.annotate("", xy=(WALL_X+dx, 1.55), xytext=(WALL_X, 1.55),
                    arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2))
        ax.text(WALL_X+dx/2+0.1, 1.68, "シーンも頭と一緒に動く\n(頭との相対位置が不変)",
                ha="center", fontsize=10, color=ORANGE)

# ---------- 下段: HMDの中の見え方 ----------
def hmd_view(ax, scale, color, label, flow):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, fc="#f4f6f8", ec="k", lw=2))
    ax.plot([0, 1], [0.32, 0.32], color="#aaaaaa", lw=1.5)          # 地平線
    cx = 0.5
    h = 0.30*scale; r = 0.11*scale
    ax.plot([cx, cx], [0.32, 0.32+h], color=color, lw=4)
    ax.add_patch(Circle((cx, 0.32+h+r*0.9), r, fc="none", ec=color, lw=2.5))
    if flow:
        for ang in np.linspace(0, 2*np.pi, 8, endpoint=False):
            v = np.array([np.cos(ang), np.sin(ang)])
            p0 = np.array([cx, 0.32+h*0.6]) + v*0.28
            ax.add_patch(FancyArrowPatch(p0, p0+v*0.10, arrowstyle="->", color=color, lw=1.8, mutation_scale=12))
    ax.text(0.5, -0.08, label, ha="center", va="top", fontsize=11, color=color)

sub = [("t0", axs[1, 0], BLUE, 1.0, False), ("t1", axs[1, 1], ORANGE, 1.0, False)]
# 下段は各列を左右2分割して「前/後」を並べる
for k in (0, 1):
    axs[1, k].axis("off")
pos = [[0.07, 0.15, 0.17, 0.2], [0.30, 0.15, 0.17, 0.2], [0.55, 0.15, 0.17, 0.2], [0.78, 0.15, 0.17, 0.2]]
specs = [(BLUE, 1.0, False, "傾斜前の見え"), (BLUE, 1.25, True, "傾斜後: 像が拡大・流れる\n(オプティックフロー あり)"),
         (ORANGE, 1.0, False, "傾斜前の見え"), (ORANGE, 1.0, False, "傾斜後: 像は不変\n(オプティックフロー = 0)")]
for p, (c, s, f, lab) in zip(pos, specs):
    a = fig.add_axes(p)
    hmd_view(a, s, c, lab, f)
fig.text(0.5, 0.385, "▼ HMDの中の見え(前方を見ている場合)", ha="center", fontsize=11)
fig.text(0.5, 0.015,
         "空間固定: 身体動揺が視覚情報として網膜に戻る(閉ループ)　／　映像固定: 視覚は常に「動いていない」と伝える(視覚ループを切断し、開眼のまま視覚情報を無効化)",
         ha="center", fontsize=10)

for ext in ("png", "svg"):
    fig.savefig(OUT / f"world_vs_head_locked.{ext}", dpi=200)
print("saved")
