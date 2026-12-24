"""Same figure as otsubo_sweep_up_016-020_mean_lp2.svg, with the 5 individual trials drawn faintly behind the mean."""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "2611" / "1220_otsubo_sweep"))
from overlay import CONDITION, SUBJECT, TRIALS, load_trial, plt, RATE, SOURCE, source_file

visual_color, target_color = "#626d78", "#176a78"


def main():
    meta_path = source_file(SOURCE / f"20261220_{SUBJECT}_{CONDITION.removeprefix('study_')}_016", "metadata.json")
    stimulus = json.loads(meta_path.read_text(encoding="utf-8-sig"))["stimulus"]
    duration = stimulus["duration_s"]
    time = np.arange(round(duration * RATE) + 1) / RATE
    loaded = [load_trial(SOURCE, trial, time) for trial in TRIALS]
    velocity = np.array([v for v, *_ in loaded])
    target = np.array([t for _, t, *_ in loaded])

    fig, left = plt.subplots(figsize=(11, 4.2), layout="constrained")
    right = left.twinx()
    stim, = left.plot(time, 100 * velocity.mean(axis=0), color=visual_color, linestyle=":", linewidth=1.2, label="刺激速度")
    trials = right.plot(time, 1000 * target.T, color=target_color, alpha=.22, linewidth=.8, zorder=1)
    mean, = right.plot(time, 1000 * target.mean(axis=0), color=target_color, linewidth=1.8, zorder=3,
                       label="目標重心変位（2 Hz LPF、5試行平均）")
    for start, end in stimulus["transition_intervals_s"]:
        left.axvspan(start, end, color="#e9edf2", zorder=0)
    left.set(xlabel="刺激開始からの時間 [s]", xlim=(0, duration), ylabel="刺激速度 [cm/s]", ylim=(-25, 25))
    limit = 1.1 * 1000 * np.abs(target).max()
    right.set(ylabel="目標重心変位 [mm]", ylim=(-limit, limit))
    for ax, color in ((left, visual_color), (right, target_color)):
        ax.yaxis.label.set_color(color)
        ax.tick_params(axis="y", colors=color)
        ax.spines["top"].set_visible(False)
    left.axhline(0, color="#dce3eb", linewidth=.65, zorder=0)
    left.grid(axis="x", color="#dce3eb", linewidth=.65)
    left.set_axisbelow(True)
    right.legend(handles=[stim, mean, trials[0]], labels=["刺激速度", "目標重心変位（2 Hz LPF、5試行平均）", "各試行（5試行）"],
                 loc="lower center", bbox_to_anchor=(.5, 1), ncols=3, frameon=False)
    for fmt in ("png", "svg"):
        fig.savefig(HERE / f"otsubo_sweep_up_016-020_mean_lp2_trials.{fmt}", dpi=160)


if __name__ == "__main__":
    main()
