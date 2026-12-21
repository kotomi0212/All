"""Overlay stimulus velocity and 2 Hz low-passed target COM for Otsubo's 0.2->0.4 Hz up-sweep (016-020)."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "261130"))
from analyze_1208_com import plt
from plot_grid_ap_com import DEFAULT_DELAY, RATE, SOURCE, read_signals, source_file
from plot_reconstructed_target_com import GRAVITY, reconstruct

SUBJECT = "otsubo"
TRIALS = range(16, 21)
CONDITION = "study_pilot_ap_0.2_0.4hz_sweep_20cm_s_5cycles_up"
LPF_HZ = 2.0
LPF_ORDER = 4  # zero-phase (sosfiltfilt), so the effective order is doubled


def load_trial(source, trial, time, subject=SUBJECT, date="20261220", condition=CONDITION):
    folder = source / f"{date}_{subject}_{condition.removeprefix('study_')}_{trial:03}"
    meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))
    stimulus = meta["stimulus"]
    if (meta["termination"] != "complete" or meta["participant"]["subject"] != subject
            or meta["participant"]["trial_number"] != trial or stimulus["condition"] != condition
            or stimulus["scene"]["environment"] != "dot_room"):
        raise ValueError(f"Unexpected recording metadata: {folder.name}")
    duration = stimulus["duration_s"]
    ct, com, qt, velocity, *_ = read_signals(folder, meta)
    if (max(np.diff(qt).max(), np.diff(ct).max()) > 0.05 or not (0 <= qt[0] <= 0.05 and qt[-1] >= duration)
            or not (ct[0] <= 0 and ct[-1] >= duration)):
        raise ValueError(f"Incomplete synchronized signals: {folder.name}")

    # Same target-COM reconstruction as the 0.2/0.4 Hz analyses (includes its own
    # 0.70 Hz smoothing of the COM), on the full record before and after the stimulus.
    full_time = np.arange(-5 * RATE, round((duration + 10) * RATE) + 1) / RATE
    full_time = full_time[(ct[0] <= full_time) & (full_time <= ct[-1])]
    position = np.interp(full_time, ct, com)
    mass = meta["weight_estimate"]["body_mass_kg"]
    height = meta["participant"]["height_cm"] / 100
    mb, lb, jb = .978 * mass, .513 * height, .0473 * mass * height ** 2
    target, = reconstruct(full_time, position, mb * GRAVITY / (jb / lb + mb * lb), DEFAULT_DELAY, orders=(0,))
    baseline = (full_time >= -3) & (full_time < -1)
    target = target - target[baseline].mean()

    # Requested 2 Hz low-pass of the target COM, applied to its finite span.
    finite = np.isfinite(target)
    filtered = np.full_like(target, np.nan)
    sos = butter(LPF_ORDER, LPF_HZ, fs=RATE, output="sos")
    filtered[finite] = sosfiltfilt(sos, target[finite])
    return (np.interp(time, qt, velocity, left=0), np.interp(time, full_time, filtered),
            stimulus, meta["participant"]["trial_number"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--format", choices=("png", "svg"), default="png")
    args = parser.parse_args()

    meta_path = source_file(args.source / f"20261220_{SUBJECT}_pilot_ap_0.2_0.4hz_sweep_20cm_s_5cycles_up_016",
                            "metadata.json")
    stimulus = json.loads(meta_path.read_text(encoding="utf-8-sig"))["stimulus"]
    duration = stimulus["duration_s"]
    time = np.arange(round(duration * RATE) + 1) / RATE
    loaded = [load_trial(args.source, trial, time) for trial in TRIALS]
    velocity = np.array([v for v, *_ in loaded])
    target = np.array([t for _, t, *_ in loaded])
    if not np.isfinite(velocity).all() or not np.isfinite(target).all():
        raise ValueError("Nonfinite waveform")

    fig, left = plt.subplots(figsize=(11, 4.2), layout="constrained")
    right = left.twinx()
    visual_color, target_color = "#626d78", "#176a78"
    stim, = left.plot(time, 100 * velocity.mean(axis=0), color=visual_color, linestyle="--",
                      linewidth=1.2, label="刺激速度")
    trials = right.plot(time, 1000 * target.T, color=target_color, alpha=.2, linewidth=.8)
    mean, = right.plot(time, 1000 * target.mean(axis=0), color=target_color, linewidth=1.7,
                       label="目標重心変位（2 Hz LPF、5試行平均）")
    for start, end in stimulus["transition_intervals_s"]:
        left.axvspan(start, end, color="#e9edf2", zorder=0)
    left.set(xlabel="刺激開始からの時間 [s]", xlim=(0, duration), ylabel="刺激速度 [cm/s]",
             ylim=(-25, 25))
    limit = 1.1 * 1000 * np.abs(target).max()
    right.set(ylabel="目標重心変位 [mm]", ylim=(-limit, limit))
    for ax, color in ((left, visual_color), (right, target_color)):
        ax.yaxis.label.set_color(color)
        ax.tick_params(axis="y", colors=color)
        ax.spines["top"].set_visible(False)
    left.axhline(0, color="#dce3eb", linewidth=.65, zorder=0)
    left.grid(axis="x", color="#dce3eb", linewidth=.65)
    left.set_axisbelow(True)
    right.legend(handles=[stim, mean, trials[0]], labels=["刺激速度", "目標重心変位（5試行平均）", "各試行"],
                 loc="lower center", bbox_to_anchor=(.5, 1), ncols=3, frameon=False)
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / f"otsubo_sweep_up_overlay.{args.format}", dpi=160)


if __name__ == "__main__":
    main()
