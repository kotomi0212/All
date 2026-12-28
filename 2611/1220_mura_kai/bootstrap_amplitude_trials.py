"""Amplitude vs number of trials: bootstrap of the stimulus-locked target-COM amplitude (same scheme as 1222_kai_mori)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import HERE, SOURCE, load_waveforms, plt, stimulus_time
from bootstrap_waveform import RECORDINGS, per_trial_amplitude

DRAWS = 10_000
SEED = 20261224


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=HERE / "bootstrap_waveform")
    parser.add_argument("--draws", type=int, default=DRAWS)
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    rows = []
    for subject, frequency, trials in RECORDINGS:
        time = stimulus_time(frequency)
        w = load_waveforms(args.source, subject, frequency, time, trials, target_com=True)
        z = per_trial_amplitude(time, w, frequency)
        total = len(z)
        for n in range(1, total + 1):
            weights = rng.multinomial(n, np.ones(total) / total, args.draws) / n
            amp = 1000 * abs(weights @ z)
            rows.append([subject, frequency, n, amp.mean(), *np.percentile(amp, [50, 5, 95, 2.5, 97.5])])
    table = pd.DataFrame(rows, columns=["subject", "Hz", "n", "mean_mm", "median_mm", "lo90_mm", "hi90_mm", "lo95_mm", "hi95_mm"])
    table.to_csv(args.output / "bootstrap_amplitude_trials.csv", index=False, float_format="%.9g", encoding="utf-8-sig")

    subjects = ["mura", "kai", "otsubo"]
    top = 1.05 * table.hi95_mm.max()
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), layout="constrained")
    for r, f in enumerate((.2, .4)):
        for c, s in enumerate(subjects):
            ax, d = axes[r, c], table[(table.subject == s) & (table.Hz == f)]
            ax.vlines(d.n, d.lo95_mm, d.hi95_mm, color="#102e48", linewidth=1.6, label="95%区間")
            ax.vlines(d.n, d.lo90_mm, d.hi90_mm, color="#6bbfb0", linewidth=6, label="90%区間")
            ax.scatter(d.n, d.mean_mm, color="#102e48", s=18, zorder=4, label="平均")
            ax.scatter(d.n, d.median_mm, marker="_", color="#d44c17", s=110, zorder=5, label="中央値")
            ax.set(title=f"被験者{subjects.index(s) + 1}  {f:g} Hz", xticks=range(1, 6), ylim=(0, 1.08 * d.hi95_mm.max()))
            if r == 1: ax.set_xlabel("抽出試行数")
            if c == 0: ax.set_ylabel("目標重心の片振幅 [mm]")
            ax.grid(alpha=.25)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=4)
    for ext in ("png", "svg"):
        fig.savefig(args.output / f"bootstrap_amplitude_trials.{ext}", dpi=170)
    print(table[table.n.isin([1, 5])].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
