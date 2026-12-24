"""共振型の二次遅れ系の周波数応答(ゲイン・位相)の概念図。モノトーン。厳密な数値は示さない。"""
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]; plt.rcParams["svg.fonttype"] = "none"
C1, C2, GR = "#111111", "#8a8a8a", "#aaaaaa"
fig, (a, b) = plt.subplots(2, 1, figsize=(5, 6.4), sharex=True, layout="constrained")
f = np.linspace(0.02, 3, 600); fn = 1.0
for z, c in [(0.15, C1), (0.7, C2)]:
    h = 1 / ((1 - (f / fn) ** 2) + 2j * z * f / fn)
    a.plot(f, abs(h), color=c, lw=2.4); b.plot(f, np.degrees(np.unwrap(np.angle(h))), color=c, lw=2.4)
a.text(1.05, 3.7, "共振", color=C1, fontsize=12)
a.text(1.5, 1.15, "減衰が大きいと\nピークは出ない", color="#555", fontsize=9)
a.text(0.03, 2.0, "低周波:入力に\nそのまま追従", fontsize=9, color="#555")
a.text(2.55, 0.55, "高周波:\n追従できない", fontsize=9, color="#555", ha="center")
b.text(0.05, -55, "低周波:\n遅れなし", fontsize=9, color="#555"); b.text(1.05, -35, "fnで -90°", fontsize=9, color="#555")
b.text(2.55, -122, "高周波:\n-180°(逆位相)", fontsize=9, color="#555", ha="center")
for x in (a, b): x.axvline(fn, color=GR, ls="--", lw=1); x.spines[["top", "right"]].set_visible(False); x.set_yticks([])
a.set_ylim(0, 4); a.set_ylabel("ゲイン(出力/入力)→")
b.set_ylim(-195, 10); b.set_ylabel("位相 →(遅れ)"); b.axhline(-90, color=GR, ls=":", lw=1)
b.set_xlim(0, 3); b.set_xticks([fn], ["固有周波数"]); b.set_xlabel("入力の周波数 →")
fig.savefig(HERE / "resonance_image.svg"); fig.savefig(HERE / "resonance_image_prev.png", dpi=100)
