"""suzuki_ta 0.1->0.5 Hz up-sweep (10 trials): stimulus velocity vs 2 Hz low-passed target COM."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1220_otsubo_sweep"))
sys.path.insert(0, str(HERE.parent / "261130"))
from overlay import load_trial, plt, RATE, SOURCE, source_file

SUBJECT = "suzuki_ta"
DATE = "20261221"
CONDITION = "study_pilot_ap_0.1_0.5hz_sweep_20cm_s_5cycles_up"
TRIALS = range(1, 11)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()

    folder = args.source / f"{DATE}_{SUBJECT}_{CONDITION.removeprefix('study_')}_001"
    stimulus = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]
    duration, blocks = stimulus["duration_s"], stimulus["frequency_blocks"]
    time = np.arange(round(duration * RATE) + 1) / RATE
    loaded = [load_trial(args.source, trial, time, SUBJECT, DATE, CONDITION) for trial in TRIALS]
    velocity = np.array([v for v, *_ in loaded])
    target = np.array([t for _, t, *_ in loaded])
    if not np.isfinite(velocity).all() or not np.isfinite(target).all():
        raise ValueError("Nonfinite waveform")
    n = len(TRIALS)

    # --- time-series overlay -------------------------------------------------
    visual_color, target_color = "#626d78", "#176a78"
    fig, left = plt.subplots(figsize=(12, 4.2), layout="constrained")
    right = left.twinx()
    stim, = left.plot(time, 100 * velocity.mean(axis=0), color=visual_color, linestyle="--", linewidth=1.1)
    trials = right.plot(time, 1000 * target.T, color=target_color, alpha=.18, linewidth=.7)
    mean, = right.plot(time, 1000 * target.mean(axis=0), color=target_color, linewidth=1.6)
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
    right.legend(handles=[stim, mean, trials[0]], labels=["刺激速度", f"目標重心変位（2 Hz LPF、{n}試行平均）", "各試行"],
                 loc="lower center", bbox_to_anchor=(.5, 1), ncols=3, frameon=False)
    args.output.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(args.output / f"suzuki_ta_sweep_up_overlay.{ext}", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
