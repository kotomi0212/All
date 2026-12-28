"""ito COP前後方向の波形: 条件ごとに1回目と2回目を縦に並べて重ねる"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plot_ito_cop_fft_overlay import load, CASES, OUT, FS, C1, C2

fig, ax = plt.subplots(4, 1, figsize=(13, 11), sharex=True, sharey=True)
for a, (name, col, c1, c2) in zip(ax, CASES):
    for (num, tag), lab, kw in ((c1, "1回目", dict(color=C1, lw=1.1)), (c2, "2回目", dict(color=C2, lw=1.1, alpha=.9))):
        x = load(tag); a.plot(np.arange(len(x)) / FS, x, label=f"{lab} ({num})", **kw)
    a.set_title(name, loc="left", fontsize=12); a.set_ylabel("COP前後方向 [mm]")
    a.set_ylim(-14, 14); a.grid(alpha=.3); a.legend(loc="upper right", ncol=2, fontsize=9)
ax[-1].set_xlabel("時間 [s]")
fig.suptitle("ito  COP前後方向の波形(平均除去)  1回目と2回目", fontsize=14)
fig.tight_layout(); fig.savefig(OUT / "ito_cop_ap_wave_overlay.png", dpi=150)
