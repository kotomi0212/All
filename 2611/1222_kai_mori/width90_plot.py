"""90%区間の幅を抽出試行数に対して描く(suzuki_ta・mori、周波数別)。"""

from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "261130"))
from analyze_1208_com import plt  # noqa: E402

SOURCES = {"suzuki_ta": (HERE.parent / "1221_suzuki_sweep/bootstrap_amplitude.csv", "#d44c17"),
           "mori": (HERE / "bootstrap_amplitude_mori.csv", "#176a78")}

tables = {s: pd.read_csv(p) for s, (p, _) in SOURCES.items()}
freqs = sorted(tables["mori"].Hz.unique())
top = 1.05 * max((t.hi90_mm - t.lo90_mm).max() for t in tables.values())
fig, axes = plt.subplots(2, 3, figsize=(15, 6.4), layout="constrained")
for ax, f in zip(axes.flat, freqs):
    for s, (_, color) in SOURCES.items():
        d = tables[s][tables[s].Hz == f]
        ax.plot(d.n, d.hi90_mm - d.lo90_mm, "o-", color=color, linewidth=1.6, markersize=5, label=s)
    ax.set(title=f"{f:g} Hz", xticks=range(1, 11), xlabel="抽出試行数", ylabel="90%区間の幅 [mm]", ylim=(0, top))
    ax.grid(alpha=.25)
last = axes.flat[-1]
last.axis("off")
last.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center", fontsize=12)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"width90.{ext}", dpi=170)
