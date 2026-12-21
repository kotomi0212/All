"""Plot 3-cycle FRFs of stimulus-aligned, five-trial mean AP COM waveforms."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "261130"))
from analyze_1208_com import fit, plt
from plot_grid_ap_com import DEFAULT_DELAY, RATE, SOURCE, read_signals, source_file
from plot_reconstructed_target_com import GRAVITY, reconstruct

CYCLES = 15
WINDOW_CYCLES = 3
TRIALS = {0.2: range(1, 6), 0.4: range(6, 11)}


def load_waveforms(source, subject, frequency, time, trials, target_com):
    duration = CYCLES / frequency
    waveforms = []
    for trial in trials:
        folder = source / f"20261220_{subject}_pilot_ap_single_sine_20cm_s_{frequency}hz_15cycles_{trial:03}"
        meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))
        stimulus = meta["stimulus"]
        block, = stimulus["frequency_blocks"]
        if (meta["termination"] != "complete" or meta["participant"]["subject"] != subject
                or meta["participant"]["trial_number"] != trial
                or stimulus["scene"]["environment"] != "dot_room"
                or block["frequency_hz"] != frequency or block["analysis_interval_s"] != [0, duration]):
            raise ValueError(f"Unexpected recording metadata: {folder.name}")

        ct, com, qt, velocity, displacement, *_ = read_signals(folder, meta)
        plate = pd.read_csv(source_file(folder, "combalance.csv"),
                            usecols=["sample_index", "pc_after_block_read_s"])
        signal_gap = max(np.diff(qt).max(), np.diff(ct).max())
        if (signal_gap > 0.05 or not (0 <= qt[0] <= 0.05 and qt[-1] >= duration)
                or not (ct[0] <= 0 and ct[-1] >= duration) or not np.all(np.diff(plate.sample_index) == 1)):
            raise ValueError(f"Incomplete synchronized signals: {folder.name}")
        receipt_gap = np.diff(plate.pc_after_block_read_s).max()
        if receipt_gap > 0.05:
            print(f"{folder.name}: maximum PC block receipt gap {1000 * receipt_gap:.1f} ms; plate samples continuous")
        visual_velocity = np.interp(time, qt, velocity, left=0)
        visual_displacement = np.interp(time, qt, displacement, left=0)
        if target_com:
            # Match the previous Otsubo analysis, including pre/post-stimulus data
            # for filtering and the delayed PD reconstruction.
            full_time = np.arange(-5 * RATE, round((duration + 10) * RATE) + 1) / RATE
            full_time = full_time[(ct[0] <= full_time) & (full_time <= ct[-1])]
            position = np.interp(full_time, ct, com)
            mass = meta["weight_estimate"]["body_mass_kg"]
            height = meta["participant"]["height_cm"] / 100
            mb, lb, jb = .978 * mass, .513 * height, .0473 * mass * height ** 2
            target, = reconstruct(full_time, position, mb * GRAVITY / (jb / lb + mb * lb),
                                  DEFAULT_DELAY, orders=(0,))
            baseline = (full_time >= -3) & (full_time < -1)
            output = np.interp(time, full_time, target - target[baseline].mean())
        else:
            output = np.interp(time, ct, com)
        waveforms.append((visual_displacement, visual_velocity, output))
    return np.array(waveforms)


def stimulus_time(frequency):
    samples = round(RATE / frequency)
    return np.arange(CYCLES * samples) / RATE


def fit_mean_cycles(time, waveforms, subject, frequency):
    samples = len(time) // CYCLES
    _, visual, output = waveforms.mean(axis=0)
    coefficients = []
    for cycle in range(CYCLES):
        use = slice(cycle * samples, (cycle + 1) * samples)
        coeff, _, r2, _ = fit(time[use], visual[use], output[use], frequency)
        if not np.isfinite(coeff).all() or r2[0] < .999 or not np.isclose(abs(coeff[0]), .2, rtol=.005):
            raise ValueError(f"Unexpected harmonic input: {subject}, {frequency} Hz, cycle {cycle + 1}")
        coefficients.append(coeff)
    return np.array(coefficients)


def estimate_windows(time, waveforms, subject, frequency, window_seconds=None):
    # Default: 3 cycles. With window_seconds, use that length rounded to whole cycles.
    window_cycles = WINDOW_CYCLES if window_seconds is None else round(window_seconds * frequency)
    coefficients = fit_mean_cycles(time, waveforms, subject, frequency)
    u, y = np.lib.stride_tricks.sliding_window_view(
        coefficients.T, window_cycles, axis=1
    )
    cross = np.mean(y * u.conj(), axis=1)
    input_power = np.mean(abs(u) ** 2, axis=1)
    output_power = np.mean(abs(y) ** 2, axis=1)
    response = cross / input_power
    coherence = abs(cross) ** 2 / (input_power * output_power)
    first_cycle = np.arange(1, len(response) + 1)
    last_cycle = first_cycle + window_cycles - 1
    return pd.DataFrame(dict(
        subject=subject, frequency_hz=frequency, n_trials=len(waveforms),
        first_cycle=first_cycle, center_cycle=first_cycle + (window_cycles - 1) / 2, last_cycle=last_cycle,
        start_s=(first_cycle - 1) / frequency, end_s=last_cycle / frequency,
        gain_ms=1000 * abs(response), phase_deg=np.angle(response, deg=True), coherence=coherence,
    ))


def estimate_five_second_windows(time, waveforms, subject, frequency):
    _, visual, target = waveforms.mean(axis=0)
    samples = 5 * RATE
    starts = np.arange(0, len(time) - samples + 1, samples)
    responses = []
    for start in starts:
        use = slice(start, start + samples)
        coeff, response, r2, _ = fit(time[use], visual[use], target[use], frequency)
        if not np.isfinite(coeff).all() or r2[0] < .999 or not np.isclose(abs(coeff[0]), .2, rtol=.005):
            raise ValueError(f"Unexpected harmonic input: {subject}, {frequency} Hz, t={start / RATE:g} s")
        responses.append(response)
    response = np.array(responses)
    return pd.DataFrame(dict(
        subject=subject, frequency_hz=frequency, n_trials=len(waveforms),
        start_s=starts / RATE, center_s=(starts + samples / 2) / RATE, end_s=(starts + samples) / RATE,
        gain_ms=1000 * abs(response), phase_deg=np.angle(response, deg=True),
    ))


def plot_five_second_windows(out, data, subject, frequency, gain_max, file_format):
    color = "#176a78"
    fig, (gain, phase) = plt.subplots(2, 1, sharex=True, figsize=(9, 5.4), layout="constrained")
    gain.plot(data.center_s, data.gain_ms, "o-", color=color, linewidth=1.5, markersize=4.5)
    gain.set(ylabel="ゲイン [ms]", ylim=(0, gain_max))
    phase.axhline(0, color="#8491a0", linewidth=.8, zorder=1)
    phase.plot(data.center_s, data.phase_deg, "o", color=color, markersize=4.5)
    phase.set(ylabel="位相 [°]", ylim=(-190, 190), yticks=[-180, -90, 0, 90, 180],
              xlabel="窓の中心時刻 [s]", xlim=(0, CYCLES / frequency))
    for ax in (gain, phase):
        ax.set_axisbelow(True)
        ax.grid(color="#dce3eb", linewidth=.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9eacb9")
    fig.savefig(out / f"{subject}_{frequency:.1f}hz.{file_format}", dpi=160)
    plt.close(fig)


def plot_windows(out, data, subject, frequency, gain_max, file_format):
    color = "#176a78"
    fig, (gain, phase, coherence) = plt.subplots(3, 1, sharex=True, figsize=(9, 7), layout="constrained")
    x = data.center_cycle
    gain.plot(x, data.gain_ms, "o-", color=color, linewidth=1.5, markersize=4.5)
    gain.set(ylabel="ゲイン [ms]", ylim=(0, gain_max))
    phase.axhline(0, color="#8491a0", linewidth=.8, zorder=1)
    phase.plot(x, data.phase_deg, "o", color=color, markersize=4.5)
    phase.set(ylabel="位相 [°]", ylim=(-190, 190), yticks=[-180, -90, 0, 90, 180])
    coherence.plot(x, data.coherence, "o-", color=color, linewidth=1.5, markersize=4.5)
    coherence.set(ylabel="コヒーレンス γ²", ylim=(-.025, 1.025), yticks=np.linspace(0, 1, 5),
                  xlabel="窓の中央周期", xticks=x,
                  xlim=(x.iloc[0] - .5, x.iloc[-1] + .5))
    for ax in (gain, phase, coherence):
        ax.set_axisbelow(True)
        ax.grid(color="#dce3eb", linewidth=.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9eacb9")
    fig.savefig(out / f"{subject}_{frequency:.1f}hz.{file_format}", dpi=160)
    plt.close(fig)


def plot_waveforms(out, time, waveforms, subject, frequency, limits, file_format):
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7), layout="constrained")
    labels = ("刺激変位 [cm]", "刺激速度 [cm/s]", "目標重心変位 [mm]")
    scales = (100, 100, 1000)
    for ax, label, scale, limit, values in zip(axes, labels, scales, limits, waveforms.transpose(1, 0, 2)):
        lines = ax.plot(time, scale * values.T, color="#176a78", alpha=.23, linewidth=.85)
        mean, = ax.plot(time, scale * values.mean(axis=0), color="#176a78", linewidth=1.7)
        ax.set(ylabel=label, ylim=(-scale * limit, scale * limit))
        ax.set_axisbelow(True)
        ax.grid(color="#dce3eb", linewidth=.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9eacb9")
    axes[-1].legend([lines[0], mean], ["各試行", "5試行平均"], loc="upper right", ncols=2)
    axes[-1].set(xlabel="刺激開始からの時間 [s]", xlim=(0, CYCLES / frequency))
    fig.savefig(out / f"{subject}_{frequency:.1f}hz.{file_format}", dpi=160)
    plt.close(fig)


def plot_overlay(out, time, waveforms, subject, frequency, limits, file_format):
    _, velocity, target = waveforms.mean(axis=0)
    fig, left = plt.subplots(figsize=(10, 3.8), layout="constrained")
    right = left.twinx()
    visual_color, target_color = "#626d78", "#176a78"
    stimulus, = left.plot(time, 100 * velocity, color=visual_color, linestyle="--",
                          linewidth=1.2, label="刺激速度")
    response, = right.plot(time, 1000 * target, color=target_color, linewidth=1.6,
                           label="目標重心変位（5試行平均）")
    left.set(xlabel="刺激開始からの時間 [s]", xlim=(0, CYCLES / frequency),
             ylabel="刺激速度 [cm/s]", ylim=(-100 * limits[1], 100 * limits[1]))
    right.set(ylabel="目標重心変位 [mm]", ylim=(-1000 * limits[2], 1000 * limits[2]))
    for ax, color in ((left, visual_color), (right, target_color)):
        ax.yaxis.label.set_color(color)
        ax.tick_params(axis="y", colors=color)
        ax.spines["top"].set_visible(False)
    left.set_axisbelow(True)
    left.grid(axis="x", color="#dce3eb", linewidth=.65)
    left.axhline(0, color="#dce3eb", linewidth=.65, zorder=0)
    right.legend(handles=[stimulus, response], loc="lower center", bbox_to_anchor=(.5, 1),
                 ncols=2, frameon=False)
    fig.savefig(out / f"{subject}_{frequency:.1f}hz.{file_format}", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--otsubo-source", type=Path, help="Include the five Otsubo recordings from this directory.")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--subjects", nargs="+", default=["mura", "kai"],
                        help="Subjects to analyze. 'otsubo' adds the 0.4 Hz trials 011-015 from --source.")
    parser.add_argument("--window-seconds", type=float,
                        help="FRF window length in seconds (default: 3 cycles; 15 s = 3 cycles at 0.2 Hz, 6 at 0.4 Hz).")
    parser.add_argument("--format", choices=("png", "svg"), default="png")
    parser.add_argument("--target-com", action="store_true", help="Use inverse-model target COM displacement.")
    analysis_mode = parser.add_mutually_exclusive_group()
    analysis_mode.add_argument("--waveforms", action="store_true", help="Plot the five trial waveforms.")
    analysis_mode.add_argument("--overlay", action="store_true", help="Overlay the mean velocity and target COM.")
    analysis_mode.add_argument("--five-second-frf", action="store_true", help="Plot gain and phase from 5-second windows.")
    args = parser.parse_args()
    recordings = {(subject, frequency): (args.source, trials)
                  for subject in args.subjects if subject != "otsubo" for frequency, trials in TRIALS.items()}
    if "otsubo" in args.subjects:
        recordings["otsubo", 0.4] = args.source, range(11, 16)
    if args.otsubo_source is not None:
        recordings["otsubo", 0.2] = args.otsubo_source, range(10, 15)
    signals = {}
    target_com = args.target_com or args.waveforms or args.overlay or args.five_second_frf
    for (subject, frequency), (source, trials) in recordings.items():
        time = stimulus_time(frequency)
        waveforms = load_waveforms(source, subject, frequency, time, trials, target_com)
        if not np.isfinite(waveforms).all():
            raise ValueError(f"Nonfinite waveform: {subject}, {frequency} Hz")
        signals[subject, frequency] = time, waveforms

    if args.waveforms or args.overlay:
        plot = plot_overlay if args.overlay else plot_waveforms
        out = args.output / ("overlay" if args.overlay else "waveforms")
        out.mkdir(parents=True, exist_ok=True)
        displayed_waves = [waves.mean(axis=0, keepdims=True) if args.overlay else waves
                           for _, waves in signals.values()]
        limits = 1.10 * np.max([np.abs(waves).max(axis=(0, 2)) for waves in displayed_waves], axis=0)
        for (subject, frequency), (time, waveforms) in signals.items():
            plot(out, time, waveforms, subject, frequency, limits, args.format)
        return

    if args.five_second_frf:
        out = args.output / "five_second_frf"
        estimate, plot = estimate_five_second_windows, plot_five_second_windows
    else:
        out = args.output / "target_com" if args.target_com else args.output
        estimate, plot = estimate_windows, plot_windows
    extra = {} if args.five_second_frf or args.window_seconds is None else dict(window_seconds=args.window_seconds)
    groups = {key: estimate(time, waveforms, *key, **extra) for key, (time, waveforms) in signals.items()}
    combined = pd.concat(groups.values(), ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out / "frf_windows.csv", index=False, float_format="%.9g", encoding="utf-8-sig")
    gain_max = 1.08 * combined.gain_ms.max()
    for (subject, frequency), data in groups.items():
        plot(out, data, subject, frequency, gain_max, args.format)


if __name__ == "__main__":
    main()
