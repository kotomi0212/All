"""代表1試行のCOP軌跡(ML-AP平面)を周波数ブロックごとに別パネルにし、色(ヒートマップ配色)で時間(周期数)を示す静止画。
行=被験者、列=刺激周波数。色=ブロック解析区間の開始からの経過周期数(0〜5)。COP定義は cop_movie.py と同じ。"""
from pathlib import Path
import json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import cop_movie as m
from overlay import SOURCE, source_file

HERE = Path(__file__).resolve().parent
rep = pd.read_csv(HERE / "representative_trials.csv", encoding="utf-8-sig").set_index("subject").trial
fig, axes = plt.subplots(4, 5, figsize=(15, 12.5), layout="constrained")
for row, (s, (date, _)) in zip(axes, m.SUBJECTS.items()):
    folder = SOURCE / f"{date}_{s}_{m.CONDITION.removeprefix('study_')}_{rep[s]:03}"
    stim = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]
    grid, ap, ml, *_ = m.cop_signals(s, date, int(rep[s]), stim["duration_s"])
    # 被験者内で軸範囲を共通化（周波数間の広がりを比較できるように）
    cx, cy = (ml.min() + ml.max()) / 2, (ap.min() + ap.max()) / 2; h = 0.55 * max(np.ptp(ml), np.ptp(ap))
    xr, yr = (cx - h, cx + h), (cy - h, cy + h)
    for ax, b in zip(row, stim["frequency_blocks"]):
        f = b["frequency_hz"]; a, e = b["analysis_interval_s"]
        k = (grid >= a) & (grid <= e); cyc = (grid[k] - a) * f
        pts = np.column_stack([ml[k], ap[k]]); segs = np.stack([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap="turbo", norm=plt.Normalize(0, 5), linewidths=1.5); lc.set_array(cyc[:-1]); ax.add_collection(lc)
        ax.plot(*pts[0], "o", color="k", ms=4); ax.plot(*pts[-1], "s", color="k", ms=4)
        ax.set(xlim=xr, ylim=yr, aspect="equal")
        ax.grid(color="#eef1f5"); ax.spines[["top", "right"]].set_visible(False)
        if row[0] is ax: ax.set_ylabel(f"{s}（試行{rep[s]}）\nAP [mm]（上=前）")
        if s == "suzuki_ta": ax.set_title(f"{f:g} Hz")
        if s == "seguchi": ax.set_xlabel("ML [mm]")
fig.colorbar(lc, ax=axes, shrink=.5, location="right", label="ブロック開始からの周期数（● 開始、■ 終了）")
fig.suptitle("代表1試行のCOP軌跡：周波数ごと・色=時間（周期）")
fig.savefig(HERE / "cop_by_frequency_time.png", dpi=130); fig.savefig(HERE / "cop_by_frequency_time.svg")
