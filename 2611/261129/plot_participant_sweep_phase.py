"""Plot stimulus-near COM phase for the November 28 and 29 sweeps."""

import argparse
import json
import sys

import numpy as np
import pandas as pd
import pywt

from analyze_quiet_stance_cwt_power_ratio import SWEEP_CONDITIONS
from plot_rest_wavelet import (
    DT, HERE, RATE_HZ, RECORDINGS, TARGET_FREQUENCIES, TIME_LIMIT, WAVELET,
    load_filtered_com_signal, morlet_cwt,
)

sys.path.insert(0, str(HERE.parent / "261128"))
from export_velocity_wavelet_phase import COM_POWER_FLOOR, INPUT_POWER_FLOOR, TICKS, plt
from plot_sweep_phase_near_stimulus import PREFIX as SEGUCHI_PREFIX
from plot_sweep_phase_near_stimulus import ordered_trials, phase_near_stimulus, plot_trials, sweep_frequency


SUBJECTS = ("kishi", "onishi", "mura")
HALF_WIDTH_HZ = 0.02
OUTPUT = HERE / "wavelet_phase_near_stimulus"
ACCELERATION_DISPLACEMENT_OUTPUT = HERE / "wavelet_phase_stimulus_acceleration_com_displacement"
VELOCITY_ACCELERATION_OUTPUT = HERE / "wavelet_phase_stimulus_velocity_com_acceleration"


def phase_at_com_peak(time, frequencies, phase, visible, com_power, stimulus, *, half_width=None):
    start, end = stimulus["analysis_interval_s"]
    columns = np.flatnonzero((time >= start) & (time <= end))
    stimulus_hz = sweep_frequency(time[columns], stimulus)
    candidates = com_power[:, columns]
    if half_width is not None:
        near = np.abs(frequencies[:, None] - stimulus_hz) <= half_width
        if not near.any(axis=0).all():
            raise ValueError("No CWT bins near the stimulus at some sweep samples")
        candidates = np.where(near, candidates, -np.inf)
    peaks = candidates.argmax(axis=0)
    phase_at_peak = np.where(visible[peaks, columns], phase[peaks, columns], np.nan)
    return pd.DataFrame({
        "time_s": time[columns],
        "com_peak_frequency_hz": frequencies[peaks],
        "com_peak_cwt_amplitude": np.sqrt(com_power[peaks, columns]),
        "stimulus_frequency_hz": stimulus_hz,
        "stimulus_angular_frequency_rad_s": 2 * np.pi * stimulus_hz,
        "phase_difference_deg": phase_at_peak,
    })


def calculate_trial(folder, scales, *, input_column, com_derivative_order, peak_phase=False):
    name = folder.name
    metadata = json.loads((folder / f"{name}_metadata.json").read_text(encoding="utf-8-sig"))
    stimulus = metadata["stimulus"]
    start, end = stimulus["analysis_interval_s"]
    if (metadata["termination"] != "complete"
            or stimulus["waveform"] != "ap_velocity_log_band_sweep"
            or stimulus["duration_s"] != TIME_LIMIT):
        raise ValueError(f"Expected a completed 100 s log sweep: {name}")

    quest = pd.read_csv(folder / f"{name}_quest.csv",
                        usecols=["stimulus_elapsed_s", input_column])
    elapsed = quest.stimulus_elapsed_s.to_numpy()
    input_time = np.arange(TIME_LIMIT * RATE_HZ) * DT
    input_time = input_time[(input_time >= elapsed[0]) & (input_time <= elapsed[-1])]
    input_signal = np.interp(input_time, elapsed, quest[input_column]) * 1000
    com_time, com_signal = load_filtered_com_signal(
        folder, metadata, derivative_order=com_derivative_order,
    )
    if peak_phase:
        # Sample the Morlet kernel directly to resolve low-frequency peaks at 90 Hz.
        frequency = WAVELET.center_frequency / (scales * DT)
        input_cwt = morlet_cwt(input_signal, scales)
        com_cwt = morlet_cwt(com_signal, scales)
    else:
        input_cwt, frequency = pywt.cwt(
            input_signal - input_signal.mean(), scales, WAVELET,
            sampling_period=DT, method="fft", precision=12,
        )
        com_cwt, _ = pywt.cwt(
            com_signal - com_signal.mean(), scales, WAVELET,
            sampling_period=DT, method="fft", precision=12,
        )
    np.testing.assert_allclose(frequency, TARGET_FREQUENCIES, rtol=1e-14)

    show = frequency <= 0.6
    input_power = np.abs(input_cwt[show])**2
    com_power = np.abs(com_cwt[show])**2
    if (not np.isfinite(input_power).all() or not np.isfinite(com_power).all()
            or input_power.max() <= 0 or com_power.max() <= 0):
        raise ValueError(f"Invalid CWT power in {name}")
    time, input_idx, com_idx = np.intersect1d(input_time, com_time, return_indices=True)
    if time[0] > start or time[-1] < end:
        raise ValueError(f"Missing stimulus or COM coverage of sweep interval: {name}")
    phase = np.angle(
        com_cwt[show][:, com_idx] * input_cwt[show][:, input_idx].conj(), deg=True,
    ).astype(np.float32)
    visible = ((input_power[:, input_idx] >= input_power.max() * INPUT_POWER_FLOOR)
               & (com_power[:, com_idx] >= com_power.max() * COM_POWER_FLOOR))
    if peak_phase:
        return stimulus, tuple(
            phase_at_com_peak(time, frequency[show], phase, visible, com_power[:, com_idx],
                              stimulus, half_width=width)
            for width in (None, HALF_WIDTH_HZ)
        )
    return stimulus, phase_near_stimulus(
        time, frequency[show], phase, visible, stimulus, HALF_WIDTH_HZ,
    )


def participant_trials(subject, scales, *, input_column, com_derivative_order, peak_phase=False):
    if subject == "seguchi":
        prefix = SEGUCHI_PREFIX
        folders = [RECORDINGS / (prefix + label) for label, _ in ordered_trials()]
    else:
        prefix = f"20261129_{subject}_100s_sweep_"
        folders = []
        for condition in SWEEP_CONDITIONS:
            matches = list(RECORDINGS.glob(f"{prefix}{condition}_*"))
            if len(matches) != 1:
                raise ValueError(f"Expected one {subject} {condition} recording, found {matches}")
            folders.extend(matches)

    for folder in folders:
        label = folder.name.removeprefix(prefix)
        stimulus, panel = calculate_trial(
            folder, scales, input_column=input_column, com_derivative_order=com_derivative_order,
            peak_phase=peak_phase,
        )
        if not label.startswith(f"band{stimulus['band']}_{stimulus['direction']}_"):
            raise ValueError(f"Recording name does not match its stimulus: {folder.name}")
        yield label, stimulus, panel


def export_peak_phase(trials, subject, output, *, shape, figsize, phase_label, half_width):
    stem = f"{subject}_{len(trials)}"
    pd.concat([data.assign(trial=label) for label, _, data in trials], ignore_index=True).to_csv(
        output / f"{stem}_peak_phase.csv", index=False, float_format="%.10g",
    )

    plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
    map_fig, map_axes = plt.subplots(*shape, figsize=figsize, sharex=True, sharey=half_width is None,
                                     layout="constrained")
    phase_fig, phase_axes = plt.subplots(*shape, figsize=figsize, sharey=True,
                                         layout="constrained")
    for map_ax, phase_ax, (label, stimulus, data) in zip(
        map_axes.flat, phase_axes.flat, trials, strict=True,
    ):
        title = f"帯域{stimulus['band']} {stimulus['direction'].capitalize()}（{label.rsplit('_', 1)[1]}）"
        valid = data.phase_difference_deg.notna()
        missing = data.loc[~valid]
        colored = data.loc[valid]
        map_ax.scatter(missing.time_s, missing.com_peak_frequency_hz,
                       s=6, color="#9b9fa8", linewidths=0)
        mesh = map_ax.scatter(colored.time_s, colored.com_peak_frequency_hz,
                              c=colored.phase_difference_deg, s=7, linewidths=0,
                              cmap="twilight_shifted", vmin=-180, vmax=180)
        map_ax.plot(data.time_s, data.stimulus_frequency_hz, color="#222733",
                    linestyle="--", linewidth=1.1, zorder=3)
        sweep_limits = np.sort([stimulus["start_frequency_hz"], stimulus["end_frequency_hz"]])
        map_limits = (0, 0.62) if half_width is None else sweep_limits + [-half_width, half_width]
        map_ax.set(title=title, xlim=stimulus["analysis_interval_s"], ylim=map_limits)
        phase_ax.scatter(colored.stimulus_angular_frequency_rad_s, colored.phase_difference_deg,
                         s=6, color="#235a8d", linewidths=0)
        if colored.empty:
            phase_ax.text(0.5, 0.5, "位相差の有効点なし", transform=phase_ax.transAxes,
                          ha="center", va="center", color="#575e6a")
        phase_ax.axhline(0, color="#575e6a", linestyle=":", linewidth=0.9)
        phase_ax.set(title=title, ylim=(-185, 185), yticks=TICKS,
                     xlim=2 * np.pi * sweep_limits)
        for ax in (map_ax, phase_ax):
            ax.set_axisbelow(True)
            ax.grid(alpha=0.22)

    display_subject = "瀬口" if subject == "seguchi" else subject
    band_label = "0.02–0.60 Hz" if half_width is None else f"刺激周波数 ±{half_width:g} Hz"
    map_fig.suptitle(f"{display_subject}さん｜COM最大振幅の周波数と位相差\n"
                     f"{phase_label} ／ 探索範囲 {band_label}\n"
                     "破線は刺激の瞬時周波数 ／ 灰色は振幅閾値未満", fontsize=14)
    map_fig.supxlabel("刺激開始からの時間 [s]")
    map_fig.supylabel("周波数 [Hz]")
    map_fig.colorbar(mesh, ax=map_axes, ticks=TICKS, shrink=0.84, label="位相差 [°]")
    phase_fig.suptitle(f"{display_subject}さん｜刺激角周波数とCOM最大振幅点の位相差\n"
                       f"{phase_label} ／ 探索範囲 {band_label}", fontsize=14)
    phase_fig.supxlabel("刺激の瞬時角周波数 [rad/s]")
    phase_fig.supylabel("COM最大振幅点の位相差 [°]")
    map_fig.savefig(output / f"{stem}_peak_phase_map.png", dpi=150)
    phase_fig.savefig(output / f"{stem}_peak_phase_vs_stimulus.png", dpi=150)
    plt.close(map_fig)
    plt.close(phase_fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subjects", nargs="*", metavar="SUBJECT")
    parser.add_argument("--peak-phase", action="store_true",
                        help="Export phase at the maximum COM CWT amplitude for each sweep sample")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--acceleration-displacement", action="store_const", dest="mode", const="accel-disp",
                       help="Use logged stimulus acceleration and high-pass filtered COM displacement")
    modes.add_argument("--velocity-acceleration", action="store_const", dest="mode", const="vel-accel",
                       help="Use logged stimulus velocity and the second derivative of filtered COM displacement")
    args = parser.parse_args()
    allowed = ("seguchi", *SUBJECTS) if args.mode or args.peak_phase else SUBJECTS
    subjects = args.subjects or allowed
    for subject in subjects:
        if subject not in allowed:
            parser.error(f"unknown subject {subject!r}, expected one of {', '.join(allowed)}")

    input_column = "ap_velocity_m_s"
    com_derivative_order = 1
    output, phase_label = OUTPUT, "COM速度 − 刺激速度"
    if args.mode == "accel-disp":
        input_column = "ap_acceleration_m_s2"
        com_derivative_order = 0
        output, phase_label = ACCELERATION_DISPLACEMENT_OUTPUT, "COM変位（HP 0.02 Hz） − 刺激加速度"
    elif args.mode == "vel-accel":
        com_derivative_order = 2
        output, phase_label = VELOCITY_ACCELERATION_OUTPUT, "COM加速度 − 刺激速度"
    if args.peak_phase:
        output = HERE / "wavelet_peak_phase" / (args.mode or "vel-vel")
        near_output = output / "near_stimulus"
        near_output.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    scales = pywt.frequency2scale(WAVELET, TARGET_FREQUENCIES * DT, precision=8)
    for subject in subjects:
        trials = list(participant_trials(
            subject, scales, input_column=input_column, com_derivative_order=com_derivative_order,
            peak_phase=args.peak_phase,
        ))
        shape = (4, 3) if subject == "seguchi" else (2, 2)
        figsize = (15.8, 11.3) if subject == "seguchi" else (12, 7.4)
        if args.peak_phase:
            for index, (destination, width) in enumerate(((output, None), (near_output, HALF_WIDTH_HZ))):
                peak_trials = [(label, stimulus, panels[index]) for label, stimulus, panels in trials]
                export_peak_phase(peak_trials, subject, destination, shape=shape, figsize=figsize,
                                  phase_label=phase_label, half_width=width)
            print(f"Saved peak phase for {subject} ({len(trials)} trials) in {output}", flush=True)
            continue
        path = output / f"{subject}_{len(trials)}_phase_near_stimulus_pm0p02hz_viridis.png"
        plot_trials(trials, "瀬口" if subject == "seguchi" else subject, HALF_WIDTH_HZ, path,
                    shape=shape, figsize=figsize, phase_label=phase_label)
        print(f"Saved {path.name}", flush=True)


if __name__ == "__main__":
    main()
