"""代表1試行(representative_trials.csv)のCOP軌跡(ML-AP平面)を、刺激周波数ブロックごとに色分けして静止画にする。
ブロック間の遷移区間は灰色。COPの定義・前処理は cop_movie.py と同じ。"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import cop_movie as m

HERE = Path(__file__).resolve().parent
rep = pd.read_csv(HERE / "representative_trials.csv", encoding="utf-8-sig").set_index("subject").trial
FCOL = {0.1: "#1b4f9c", 0.2: "#2a9d8f", 0.3: "#8ab017", 0.4: "#f2a007", 0.5: "#d62f2f"}
fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
for ax, (s, (date, _)) in zip(axes.flat, m.SUBJECTS.items()):
    # 試行の読み込み・刺激情報
    from overlay import SOURCE, source_file
    import json
    folder = SOURCE / f"{date}_{s}_{m.CONDITION.removeprefix('study_')}_{rep[s]:03}"
    stim = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]
    grid, ap, ml, *_ = m.cop_signals(s, date, int(rep[s]), stim["duration_s"])
    inblock = np.zeros(len(grid), bool)
    for b in stim["frequency_blocks"]:
        a, e = b["analysis_interval_s"]; k = (grid >= a) & (grid <= e); inblock |= k
        ax.plot(ml[k], ap[k], color=FCOL[round(b["frequency_hz"], 1)], lw=1.3)
    ax.set_title(f"{s}（試行{rep[s]}）"); ax.set_xlabel("ML [mm]"); ax.set_ylabel("AP [mm]（上=前）")
    ax.set_aspect("equal", "datalim"); ax.grid(color="#eef1f5"); ax.spines[["top", "right"]].set_visible(False)
axes[0, 0].legend([Line2D([], [], color=c, lw=2) for c in FCOL.values()], [f"{f:g} Hz" for f in FCOL], frameon=False, title="刺激周波数")
fig.suptitle("代表1試行のCOP軌跡（周波数ブロック別・解析区間のみ）")
fig.savefig(HERE / "cop_by_frequency.png", dpi=150); fig.savefig(HERE / "cop_by_frequency.svg")
