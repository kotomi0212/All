"""4人(suzuki_ta, mori, otsubo, seguchi)の周期別FRFを、周波数ごとの平均(位相は円平均)を線で結び、ひげは周期間の最小〜最大で描く(当てはめなし)。"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]; plt.rcParams["svg.fonttype"] = "none"
data = pd.concat([pd.read_csv(HERE / f, encoding="utf-8-sig") for f in ("frf_1cycle_8trials.csv", "frf_1cycle_8trials_otsubo_seguchi.csv")])
SUBJ = ["suzuki_ta", "mori", "otsubo", "seguchi"]
COL = {"suzuki_ta": "#176a78", "mori": "#d44c17", "otsubo": "#7b5ea7", "seguchi": "#555555"}
freqs = sorted(data.frequency_hz.unique())
metrics = [("gain_ms", "ゲイン [ms]"), ("phase_deg", "位相 [°]"), ("coherence", "コヒーレンス")]
fig, axes = plt.subplots(3, 1, figsize=(7, 9), sharex=True, layout="constrained")
for ax, (col, label) in zip(axes, metrics):
    for k, s in enumerate(SUBJ):
        pos = [f * (1 + 1.6 * (k - 1.5) * 0.012) for f in freqs]
        vals = [data[(data.subject == s) & (data.frequency_hz == f)][col].to_numpy() for f in freqs]
        mean = [np.degrees(np.angle(np.exp(1j * np.radians(v)).mean())) if col == "phase_deg" else v.mean() for v in vals]
        wrap = [m + (v - m + 180) % 360 - 180 if col == "phase_deg" else v for m, v in zip(mean, vals)]
        ax.errorbar(pos, mean, yerr=[[m - w.min() for m, w in zip(mean, wrap)], [w.max() - m for m, w in zip(mean, wrap)]],
                    fmt="o-", color=COL[s], capsize=4, lw=1.4, ms=5, label=s)
    ax.set_xscale("log"); ax.set_ylabel(label); ax.grid(color="#dce3eb", lw=.65, which="both"); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if col == "phase_deg": ax.axhline(0, color="#8491a0", lw=.8)
    elif col == "coherence": ax.set_ylim(0, 1.05)
    else: ax.set_ylim(0, None)
axes[-1].set_xticks(freqs, [f"{f:g}" for f in freqs]); axes[-1].minorticks_off(); axes[-1].set_xlabel("周波数 [Hz]")
axes[-1].set_xlim(min(freqs) * .85, max(freqs) * 1.18); axes[0].legend(frameon=False)
fig.savefig(HERE / "bode_mean_whisker_4subjects.svg")
