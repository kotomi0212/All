"""共振型の二次遅れ系の周波数応答(ゲイン)の概念図。厳密な数値は示さない。"""
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]; plt.rcParams["svg.fonttype"] = "none"
C1, C2, GR = "#d44c17", "#176a78", "#8491a0"
fig, a = plt.subplots(figsize=(5, 3.8), layout="constrained")
f = np.linspace(0.02, 3, 500); fn = 1.0
for z, c in [(0.15, C1), (0.7, C2)]:
    a.plot(f, 1 / np.sqrt((1 - (f / fn) ** 2) ** 2 + (2 * z * f / fn) ** 2), color=c, lw=2.4)
a.text(1.05, 3.7, "共振", color=C1, fontsize=12)
a.text(1.5, 1.15, "減衰が大きいと\nピークは出ない", color=C2, fontsize=9)
a.axvline(fn, color=GR, ls="--", lw=1); a.text(fn, -0.22, "固有周波数", ha="center", fontsize=10, color="#555")
a.text(0.03, 2.0, "低周波:入力に\nそのまま追従", fontsize=9, color="#555")
a.text(2.55, 0.55, "高周波:\n追従できない", fontsize=9, color="#555", ha="center")
a.set_xlim(0, 3); a.set_ylim(-0.35, 4); a.set_xticks([]); a.set_yticks([])
a.set_xlabel("入力の周波数 →", labelpad=6); a.set_ylabel("ゲイン(出力/入力)→")
a.spines[["top", "right"]].set_visible(False)
fig.savefig(HERE / "resonance_image.svg"); fig.savefig(HERE / "resonance_image_prev.png", dpi=100)
