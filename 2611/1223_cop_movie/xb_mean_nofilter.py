"""試行平均の床反力由来COM x_b（フィルタなし）を、2 Hz LPFをかけた平均COP(AP)(cop_lpf2hz.py)と並べる。
x_b = (Mx - c Fy)/(m_b g)（各試行、生の床反力から。補間と-3〜-1 sの平均を引くオフセット除去のみ）→試行平均。
データは chain_nofilter.py が保存した chain_nofilter_{subject}.csv の xb_mean_mm と cop_lpf2hz_{subject}.csv の mean。"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import cop_movie as m
from overlay import SOURCE, source_file

HERE = Path(__file__).resolve().parent
blocks = json.loads(source_file(SOURCE / f"20261222_mori_{m.CONDITION.removeprefix('study_')}_001", "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]["frequency_blocks"]
fig, axes = plt.subplots(2, 4, figsize=(24, 6.5), layout="constrained", sharex=True)
for j, s in enumerate(["suzuki_ta", "mori", "otsubo", "seguchi"]):
    cop = pd.read_csv(HERE / f"cop_lpf2hz_{s}.csv"); xb = pd.read_csv(HERE / f"chain_nofilter_{s}.csv")
    lim = 1.1 * max(cop["mean"].abs().max(), xb.xb_mean_mm.abs().max())
    for i, (t, y, lab) in enumerate([(cop.time_s, cop["mean"], "平均COP(AP) 2 Hz LPF [mm]"), (xb.time_s, xb.xb_mean_mm, r"平均 $x_b$（フィルタなし）[mm]")]):
        ax = axes[i, j]; ax.plot(t, y, color=m.COL[s], lw=1.2 if i else 1.6); ax.set_ylim(-lim, lim); ax.set_ylabel(lab, fontsize=9)
        for b in blocks: ax.axvline(b["analysis_interval_s"][0], color="#dce3eb", lw=.6, zorder=0)
        ax.axhline(0, color="#dce3eb", lw=.6); ax.set_xlim(0, t.iloc[-1]); ax.spines[["top", "right"]].set_visible(False)
    axes[0, j].set_title(f"{s}（縦軸 ±{lim:.0f} mm）", color=m.COL[s]); axes[1, j].set_xlabel("時間 [s]")
fig.suptitle(r"試行平均: COP(AP) 2 Hz LPF（上）と 床反力由来 $x_b$ フィルタなし（下）", fontsize=13)
fig.savefig(HERE / "xb_mean_nofilter.png", dpi=80)
