"""Plot the archived COM–stimulus phase near each sweep's instantaneous frequency."""

import argparse
import json

import numpy as np

from export_velocity_wavelet_phase import GRAY, OUTPUT, RECORDINGS, TICKS, add_ridge, plt


PREFIX = "20261128_seguchi_100s_sweep_"


def read_trial(folder):
    stem = folder.name
    label = stem.removeprefix(PREFIX)
    metadata = json.loads((folder / f"{stem}_metadata.json").read_text(encoding="utf-8-sig"))
    stimulus = metadata["stimulus"]
    if metadata["termination"] != "complete" or stimulus["waveform"] != "ap_velocity_log_band_sweep":
        raise ValueError(f"Expected a completed log sweep: {label}")
    return label, stimulus


def ordered_trials():
    trials = [read_trial(folder) for folder in sorted(RECORDINGS.glob(PREFIX + "*"))]
    grouped = {(band, direction): [] for band in (1, 2, 3) for direction in ("up", "down")}
    for label, stimulus in sorted(trials, key=lambda trial: int(trial[0].rsplit("_", 1)[1])):
        grouped[stimulus["band"], stimulus["direction"]].append((label, stimulus))
    if any(len(group) != 2 for group in grouped.values()):
        raise ValueError("Expected two trials per band and direction")
    return [grouped[band, direction][repeat]
            for repeat in range(2) for direction in ("up", "down") for band in (1, 2, 3)]


def sample_edges(points):
    half_step = (points[1] - points[0]) / 2
    return np.r_[points - half_step, points[-1] + half_step]


def sweep_frequency(time, stimulus):
    start, end = stimulus["analysis_interval_s"]
    first, last = stimulus["start_frequency_hz"], stimulus["end_frequency_hz"]
    return first * (last / first) ** np.clip((time - start) / (end - start), 0, 1)


def phase_near_stimulus(time, frequencies, phase, visible, stimulus, half_width):
    first, last = stimulus["start_frequency_hz"], stimulus["end_frequency_hz"]
    low, high = min(first, last) - half_width, max(first, last) + half_width
    rows = (frequencies >= low) & (frequencies <= high)
    frequencies = frequencies[rows]
    phase = phase[rows]
    visible = visible[rows]
    if frequencies.size < 2:
        raise ValueError("Insufficient CWT frequencies in the display band")
    track = sweep_frequency(time, stimulus)
    near = np.abs(frequencies[:, None] - track) <= half_width
    values = np.ma.array(phase, mask=~(near & visible & np.isfinite(phase)))
    return time, frequencies, track, values, (low, high)


def archive_panel(label, stimulus, half_width):
    with np.load(OUTPUT / f"{label}_phase.npz") as archive:
        return phase_near_stimulus(
            archive["difference_time_s"], archive["frequency_hz"], archive["phase_difference_deg"],
            archive["difference_visible"], stimulus, half_width,
        )


def plot_trials(trials, subject, half_width, path, *, shape, figsize,
                phase_label="COM速度 − 刺激速度"):
    plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
    fig, axes = plt.subplots(*shape, figsize=figsize, sharex=True, sharey="col",
                             layout="constrained")
    cmap = plt.get_cmap("viridis").with_extremes(bad=GRAY)
    for ax, (label, stimulus, panel) in zip(axes.flat, trials, strict=True):
        time, frequencies, track, phase, limits = panel
        mesh = ax.pcolormesh(sample_edges(time), sample_edges(frequencies), phase,
                             shading="flat", cmap=cmap, vmin=-180, vmax=180, rasterized=True)
        add_ridge(ax, time, track)
        for edge in stimulus["analysis_interval_s"]:
            ax.axvline(edge, color="#6a717c", ls=":", lw=0.7)
        trial = label.rsplit("_", 1)[1]
        ax.set(title=f"帯域{stimulus['band']} {stimulus['direction'].capitalize()}（{trial}）",
               xlim=(0, stimulus["duration_s"]), ylim=limits)
        ax.yaxis.set_major_formatter("{x:.2f}")
    fig.suptitle(f"{subject}さん {axes.size}試行｜{phase_label}のウェーブレット位相差\n"
                 f"白線は刺激の瞬時周波数 ／ ±{half_width:g} Hz内の位相差を表示",
                 fontsize=15)
    fig.supxlabel("刺激開始からの実時間 [s]")
    fig.supylabel("周波数 [Hz]")
    fig.colorbar(mesh, ax=axes, ticks=TICKS, shrink=0.84, label="位相差 [°]")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--half-width-hz", type=float, default=0.02,
                        help="Distance from the stimulus frequency to display (default: 0.02 Hz)")
    args = parser.parse_args()
    half_width = args.half_width_hz
    if not np.isfinite(half_width) or half_width <= 0:
        parser.error("--half-width-hz must be finite and positive")

    trials = [(label, stimulus, archive_panel(label, stimulus, half_width))
              for label, stimulus in ordered_trials()]
    width_label = f"{half_width:g}".replace(".", "p")
    path = OUTPUT / f"all_12_phase_near_stimulus_pm{width_label}hz_viridis.png"
    plot_trials(trials, "瀬口", half_width, path, shape=(4, 3), figsize=(15.8, 11.3))


if __name__ == "__main__":
    main()
