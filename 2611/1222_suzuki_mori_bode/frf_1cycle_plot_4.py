"""1周期窓の周波数ごとのゲイン・位相・コヒーレンス(4人)。各周期の点と周波数ごとの平均。"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
HERE = Path(__file__).resolve().parent
d = pd.concat([pd.read_csv(HERE / "frf_1cycle_8trials.csv", encoding="utf-8-sig"), pd.read_csv(HERE / "frf_1cycle_8trials_otsubo_seguchi.csv", encoding="utf-8-sig")])
COL = {"suzuki_ta": "#176a78", "mori": "#d44c17", "otsubo": "#7b5ea7", "seguchi": "#555555"}
fig, ax = plt.subplots(3, 1, figsize=(7.5, 9.5), sharex=True, layout="constrained")
for sub, c in COL.items():
    g = d[d.subject == sub]
    for a, col in zip(ax, ["gain_ms", "phase_deg", "coherence"]):
        a.plot(g.frequency_hz, g[col], "o", color=c, alpha=.35, ms=5)
        if col == "phase_deg":
            m = g.groupby("frequency_hz")[col].apply(lambda v: np.degrees(np.angle(np.exp(1j * np.radians(v)).mean())))
        else:
            m = g.groupby("frequency_hz")[col].mean()
        a.plot(m.index, m.values, "-o", color=c, lw=1.8, ms=7, label=f"{sub}(平均)")
ax[0].set_ylabel("ゲイン [ms]"); ax[0].set_ylim(0, None); ax[0].legend(frameon=False)
ax[1].set_ylabel("位相 [°]"); ax[1].axhline(0, color="#8491a0", lw=.8); ax[1].set_ylim(-190, 190); ax[1].set_yticks([-180, -90, 0, 90, 180])
ax[2].set_ylabel("コヒーレンス"); ax[2].set_ylim(0, 1); ax[2].set_xlabel("周波数 [Hz]")
for a in ax:
    a.set_xscale("log"); a.grid(color="#dce3eb", lw=.65, which="both"); a.spines[["top", "right"]].set_visible(False)
ax[2].set_xticks([.1, .2, .3, .4, .5], ["0.1", "0.2", "0.3", "0.4", "0.5"]); ax[2].minorticks_off(); ax[2].set_xlim(.08, .6)
fig.savefig(HERE / "frf_1cycle_plot_4.png", dpi=150)
