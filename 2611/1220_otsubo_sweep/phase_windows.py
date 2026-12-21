"""Phase of 2 Hz low-passed target COM relative to stimulus velocity, in 3-cycle windows, for each constant-frequency block of the 016-020 up-sweep."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "261130"))
from analyze_1208_com import fit
from overlay import SUBJECT, TRIALS, load_trial, plt, RATE, SOURCE, source_file

WINDOW_CYCLES = 3


def cycle_coefficients(time, velocity, target, block):
    """Harmonic (constant + trend + sin + cos) complex coefficients of every whole cycle in the block."""
    frequency = block["frequency_hz"]
    start, end = block["analysis_interval_s"]
    samples = round(RATE / frequency)
    first = round(start * RATE)
    cycles = round((end - start) * frequency)
    coefficients = []
    for cycle in range(cycles):
        use = slice(first + cycle * samples, first + (cycle + 1) * samples)
        coeff, _, r2, _ = fit(time[use], velocity[use], target[use], frequency)
        if not np.isfinite(coeff).all() or r2[0] < .999 or not np.isclose(abs(coeff[0]), .2, rtol=.005):
            raise ValueError(f"Unexpected harmonic input: {frequency} Hz, cycle {cycle + 1}")
        coefficients.append(coeff)
    return np.array(coefficients)  # (cycles, 2): input U, output Y


def window_phase(coefficients):
    """Complex H1 (sum Y U* / sum |U|^2) in sliding WINDOW_CYCLES windows -> phase [deg]."""
    u, y = np.lib.stride_tricks.sliding_window_view(coefficients.T, WINDOW_CYCLES, axis=1)
    return np.angle(np.sum(y * u.conj(), axis=1) / np.sum(abs(u) ** 2, axis=1), deg=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--format", choices=("png", "svg"), default="png")
    args = parser.parse_args()

    meta_path = source_file(args.source / f"20261220_{SUBJECT}_pilot_ap_0.2_0.4hz_sweep_20cm_s_5cycles_up_016",
                            "metadata.json")
    stimulus = json.loads(meta_path.read_text(encoding="utf-8-sig"))["stimulus"]
    blocks = stimulus["frequency_blocks"]
    time = np.arange(round(stimulus["duration_s"] * RATE) + 1) / RATE
    loaded = [load_trial(args.source, trial, time) for trial in TRIALS]
    velocity = np.array([v for v, *_ in loaded])
    target = np.array([t for _, t, *_ in loaded])
    if not np.isfinite(velocity).all() or not np.isfinite(target).all():
        raise ValueError("Nonfinite waveform")

    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
    color = "#176a78"
    for ax, block in zip(axes, blocks):
        frequency = block["frequency_hz"]
        mean_phase = window_phase(cycle_coefficients(time, velocity.mean(axis=0), target.mean(axis=0), block))
        trial_phase = np.array([window_phase(cycle_coefficients(time, v, t, block))
                                for v, t in zip(velocity, target)])
        first = np.arange(1, len(mean_phase) + 1)
        center = first + (WINDOW_CYCLES - 1) / 2
        ax.axhline(0, color="#8491a0", linewidth=.8, zorder=1)
        for phase, trial in zip(trial_phase, TRIALS):
            ax.plot(center, phase, "o", color=color, alpha=.3, markersize=4,
                    label="各試行" if trial == TRIALS[0] else None)
        ax.plot(center, mean_phase, "o-", color=color, linewidth=1.6, markersize=6, label="5試行平均波形")
        ax.set(title=f"{frequency} Hz 区間（{block['analysis_interval_s'][0]:.1f}–{block['analysis_interval_s'][1]:.1f} s）",
               xlabel=f"{WINDOW_CYCLES}周期窓の中央周期（区間内）", xticks=center,
               ylim=(-190, 190), yticks=[-180, -90, 0, 90, 180])
        ax.set_axisbelow(True)
        ax.grid(color="#dce3eb", linewidth=.65)
        ax.spines[["top", "right"]].set_visible(False)
        for i, phase in enumerate(mean_phase):
            rows.append(dict(frequency_hz=frequency, first_cycle=first[i], center_cycle=center[i],
                             last_cycle=first[i] + WINDOW_CYCLES - 1, kind="mean_waveform", trial="", phase_deg=phase))
            for trial, values in zip(TRIALS, trial_phase):
                rows.append(dict(frequency_hz=frequency, first_cycle=first[i], center_cycle=center[i],
                                 last_cycle=first[i] + WINDOW_CYCLES - 1, kind="trial", trial=trial,
                                 phase_deg=values[i]))
    axes[0].set(ylabel="位相（刺激速度に対する目標重心変位）[°]")
    axes[0].legend(loc="lower left", frameon=False)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output / "phase_windows.csv", index=False, float_format="%.9g",
                              encoding="utf-8-sig")
    fig.savefig(args.output / f"otsubo_sweep_up_phase.{args.format}", dpi=160)
    print(pd.DataFrame(rows).query("kind == 'mean_waveform'")[["frequency_hz", "first_cycle", "last_cycle", "phase_deg"]])


if __name__ == "__main__":
    main()
