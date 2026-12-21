"""3周期窓FRF(target_com/frf_windows.csv。otsuboの0.4 Hzは1220_otsubo_04側)の位相・ゲインを被験者ごとに箱ひげ図で示す。使い方: frf_boxplot.py [周波数Hz] [phase|gain]。ゲインの縦軸は両周波数で共通。
被験者1=mura, 2=kai, 3=otsubo(スライドの並び順)。窓は1周期ずつずれて重なるので、箱は窓間のばらつきの記述であり信頼区間ではない。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "261130"))
from analyze_1208_com import plt  # noqa: E402

ORDER = {"mura": "被験者1", "kai": "被験者2", "otsubo": "被験者3"}
FREQUENCY = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
data = pd.concat([pd.read_csv(HERE / "target_com" / "frf_windows.csv"),
                  pd.read_csv(HERE.parent / "1220_otsubo_04" / "target_com" / "frf_windows.csv")])
METRIC = sys.argv[2] if len(sys.argv) > 2 else "phase"
GAIN_MAX = 1.08 * data.gain_ms.max()
data = data[data.frequency_hz == FREQUENCY].drop_duplicates(["subject", "center_cycle"])
color = "#176a78"

fig, ax = plt.subplots(figsize=(4.6, 4.2), layout="constrained")
values = [data[data.subject == s][f"{METRIC}_" + ("ms" if METRIC == "gain" else "deg")].to_numpy() for s in ORDER]
if METRIC == "phase":
    ax.axhline(0, color="#8491a0", linewidth=.8, zorder=1)
ax.boxplot(values, widths=.5, showmeans=False, patch_artist=True, zorder=2,
           boxprops=dict(facecolor="#d6e8eb", edgecolor=color), medianprops=dict(color=color, linewidth=1.8),
           whiskerprops=dict(color=color), capprops=dict(color=color),
           flierprops=dict(marker="o", markerfacecolor=color, markeredgecolor=color, markersize=4))
rng = np.random.default_rng(0)
for i, v in enumerate(values, 1):
    ax.plot(i + rng.uniform(-.12, .12, len(v)), v, "o", color=color, markersize=3.5, alpha=.55, zorder=3)
if METRIC == "phase":
    ax.set(ylabel="位相 [°]", ylim=(-190, 190), yticks=[-180, -90, 0, 90, 180])
else:
    ax.set(ylabel="ゲイン [ms]", ylim=(0, GAIN_MAX))
ax.set_xticks(range(1, 4), list(ORDER.values()))
ax.set_axisbelow(True)
ax.grid(axis="y", color="#dce3eb", linewidth=.65)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["left", "bottom"]].set_color("#9eacb9")
for ext in ("svg", "png"):
    fig.savefig(HERE / f"{METRIC}_boxplot_{FREQUENCY:.1f}hz.{ext}", dpi=160)
