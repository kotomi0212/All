"""本実験(0.1->0.5 Hz上昇スイープ)の全試行(suzuki_ta 10, mori 10, otsubo 8, seguchi 8)のCOP(AP)時刻歴を、被験者ごとに4列に並べた横長の1枚のpng。
COP定義・前処理は cop_movie.py と同じ(刺激前平均を原点、5 Hz LPF)。"""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
import cop_movie as m
from overlay import SOURCE, source_file

HERE = Path(__file__).resolve().parent
TR = {"suzuki_ta": ("20261221", range(1, 11)), "mori": ("20261222", range(1, 11)),
      "otsubo": ("20261222", range(11, 19)), "seguchi": ("20261222", range(101, 109))}
items = []
for s, (date, trials) in TR.items():
    for t in trials:
        folder = SOURCE / f"{date}_{s}_{m.CONDITION.removeprefix('study_')}_{t:03}"
        meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))
        if meta["termination"] != "complete": print("skip incomplete", folder.name); continue
        g, ap, *_ = m.cop_signals(s, date, t, meta["stimulus"]["duration_s"])
        items.append((s, t, g, ap, meta["stimulus"]))
print(len(items), "trials")
blocks = items[0][4]["frequency_blocks"]
n_of = {s: sum(1 for i in items if i[0] == s) for s in TR}
ylim = {s: 1.05 * max(np.abs(i[3]).max() for i in items if i[0] == s) for s in TR}
fig, axes = plt.subplots(11, 4, figsize=(24, 14.5), layout="constrained")
for ax in axes.flat: ax.axis("off")
cols = list(TR); count = {s: 0 for s in TR}
for (s, t, g, ap, stim) in items:
    ax = axes[count[s], cols.index(s)]; count[s] += 1; ax.axis("on")
    ax.plot(g, ap, color=m.COL[s], lw=.8)
    for b in blocks:
        ax.axvline(b["analysis_interval_s"][0], color="#dce3eb", lw=.6, zorder=0)
    ax.set_xlim(0, g[-1]); ax.set_ylim(-ylim[s], ylim[s]); ax.axhline(0, color="#dce3eb", lw=.6)
    ax.set_ylabel(f"No.{t}", rotation=0, ha="right", va="center", fontsize=8, color=m.COL[s])
    ax.tick_params(labelsize=7); ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelbottom=False)
    if count[s] == 1: ax.set_title(f"{s}（縦軸 ±{ylim[s]:.0f} mm）", color=m.COL[s], fontsize=11)
for s in TR:
    own = [i for i in items if i[0] == s]; g = own[0][2]; mean = np.mean([i[3] for i in own], axis=0)
    ax = axes[n_of[s], cols.index(s)]; ax.axis("on")
    ax.plot(g, mean, color=m.COL[s], lw=1.8)
    for b in blocks: ax.axvline(b["analysis_interval_s"][0], color="#dce3eb", lw=.6, zorder=0)
    ax.set_xlim(0, g[-1]); ax.set_ylim(-ylim[s], ylim[s]); ax.axhline(0, color="#dce3eb", lw=.6)
    ax.set_ylabel(f"平均\n(n={n_of[s]})", rotation=0, ha="right", va="center", fontsize=8, color=m.COL[s], fontweight="bold")
    ax.tick_params(labelsize=7); ax.spines[["top", "right"]].set_visible(False); ax.set_xlabel("時間 [s]", fontsize=8)
    ax.set_facecolor("#f6f8fa")
fig.suptitle("COP(AP)時刻歴 全試行（mm、前が正。縦の薄線＝周波数ブロック開始: 0.1/0.2/0.3/0.4/0.5 Hz）", fontsize=13)
fig.savefig(HERE / "cop_timeseries_all.png", dpi=80)
