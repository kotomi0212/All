"""Trial-count bootstrap of the stimulus-locked target-COM amplitude (mori up-sweep, per frequency block).

Per trial and block: fit a sinusoid at the stimulus frequency to the last 3 cycles of the 2 Hz low-passed target COM,
and keep its complex amplitude relative to the stimulus phase. For n = 1..10, draw n of the 10 trials with replacement
(10,000 times), average the complex amplitudes (waves averaged with their phase relative to the stimulus kept),
and take the half-amplitude of the mean. Same scheme as 1211_seguchi_repeats/bootstrap_10.py.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1220_otsubo_sweep"))
sys.path.insert(0, str(HERE.parent / "261130"))
SUBJECT, DATE, TRIALS = "mori", "20261222", range(1, 11)
CONDITION = "study_pilot_ap_0.1_0.5hz_sweep_20cm_s_5cycles_up"
from analyze_1208_com import fit
from overlay import RATE, SOURCE, load_trial, plt, source_file

DRAWS = 10000
SEED = 1222
LAST_CYCLES = 3


def last_cycles_amplitude(time, velocity, target, block):
    """Complex target amplitude [m] relative to the stimulus phase, from a sinusoid fit to the last LAST_CYCLES cycles."""
    f = block["frequency_hz"]
    start, end = block["analysis_interval_s"]
    samples = round(RATE / f)
    cycles = round((end - start) * f)
    first = round(start * RATE) + (cycles - LAST_CYCLES) * samples
    use = slice(first, first + LAST_CYCLES * samples)
    (u, y), _, r2, _ = fit(time[use], velocity[use], target[use], f)
    if not np.isclose(abs(u), .2, rtol=.005) or r2[0] < .999:
        raise ValueError(f"Unexpected harmonic input: {f} Hz")
    return y * np.conj(u) / abs(u)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--draws", type=int, default=DRAWS)
    args = parser.parse_args()

    folder = args.source / f"{DATE}_{SUBJECT}_{CONDITION.removeprefix('study_')}_001"
    stimulus = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]
    blocks = stimulus["frequency_blocks"]
    time = np.arange(round(stimulus["duration_s"] * RATE) + 1) / RATE
    loaded = [load_trial(args.source, t, time, SUBJECT, DATE, CONDITION) for t in TRIALS]
    velocity = np.array([v for v, *_ in loaded])
    target = np.array([t for _, t, *_ in loaded])
    if not np.isfinite(velocity).all() or not np.isfinite(target).all():
        raise ValueError("Nonfinite waveform")
    total = len(TRIALS)

    rng = np.random.default_rng(SEED)
    rows = []
    for block in blocks:
        z = np.array([last_cycles_amplitude(time, v, t, block) for v, t in zip(velocity, target)])  # [m]
        for n in range(1, total + 1):
            weights = rng.multinomial(n, np.ones(total) / total, args.draws) / n
            amplitude = 1000 * abs(weights @ z)  # [mm]
            rows.append([block["frequency_hz"], n, amplitude.mean(), *np.percentile(amplitude, [50, 5, 95, 2.5, 97.5])])
    table = pd.DataFrame(rows, columns=["Hz", "n", "mean_mm", "median_mm", "lo90_mm", "hi90_mm", "lo95_mm", "hi95_mm"])
    assert np.isfinite(table.to_numpy()).all()
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / "bootstrap_amplitude_mori.csv", index=False, float_format="%.9g", encoding="utf-8-sig")

    top = 1.05 * table.hi95_mm.max()
    fig, axes = plt.subplots(2, 3, figsize=(17, 6.6), layout="constrained")
    for ax, block in zip(axes.flat, blocks):
        f = block["frequency_hz"]
        d = table[table.Hz == f]
        ax.vlines(d.n, d.lo95_mm, d.hi95_mm, color="#102e48", linewidth=1.6, label="95%区間")
        ax.vlines(d.n, d.lo90_mm, d.hi90_mm, color="#6bbfb0", linewidth=6, label="90%区間")
        ax.scatter(d.n, d.mean_mm, color="#102e48", s=18, zorder=4, label="平均")
        ax.scatter(d.n, d.median_mm, marker="_", color="#d44c17", s=110, zorder=5, label="中央値")
        ax.set(title=f"{f:g} Hz   |   目標重心の片振幅", xticks=range(1, total + 1), xlabel="抽出試行数",
               ylabel="片振幅 [mm]", ylim=(0, top))
        ax.grid(alpha=.25)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, 1), ncols=4, frameon=True, fontsize=11, columnspacing=1.2, handlelength=1.2, borderpad=.5)
    for ext in ("png", "svg"):
        fig.savefig(args.output / f"bootstrap_amplitude_mori.{ext}", dpi=170)
    print(table[table.n.isin([1, 5, 10])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
