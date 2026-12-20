"""Compare the first five cycles with cycles 6–15 by moving-block bootstrap."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import HERE, SOURCE, TRIALS, fit_mean_cycles, load_waveforms, stimulus_time

REPLICATES = 20_000


def response(coefficients):
    u, y = np.moveaxis(coefficients, -1, 0)
    return np.sum(y * u.conj(), axis=-1) / np.sum(abs(u) ** 2, axis=-1)


def bootstrap(coefficients, rng):
    # Sample adjacent two-cycle blocks within each interval. Sample one
    # single cycle if needed to preserve the original interval length.
    n = len(coefficients)
    starts = rng.integers(0, n - 1, size=(REPLICATES, n // 2))
    indices = (starts[..., None] + np.arange(2)).reshape(REPLICATES, -1)
    if n % 2:
        indices = np.column_stack([indices, rng.integers(0, n, size=REPLICATES)])
    return response(coefficients[indices])


def compare(source, subject, frequency, trials, rng):
    time = stimulus_time(frequency)
    waveforms = load_waveforms(source, subject, frequency, time, trials, target_com=True)
    coefficients = fit_mean_cycles(time, waveforms, subject, frequency)
    early, late = coefficients[:5], coefficients[5:]
    early_h, late_h = response(early), response(late)
    ratio = early_h / late_h
    draws = bootstrap(early, rng) / bootstrap(late, rng)
    gain_difference = 100 * (abs(draws) - 1)
    # Anchor the interval to the observed angle so values can cross ±180°.
    phase_difference = np.angle(ratio, deg=True) + np.angle(draws / ratio, deg=True)
    gain_lo, gain_hi = np.quantile(gain_difference, [.025, .975])
    phase_lo, phase_hi = np.quantile(phase_difference, [.025, .975])
    phase_within = abs(np.angle(draws, deg=True)) <= 15
    return dict(
        subject=subject, frequency_hz=frequency,
        gain_first5_ms=1000 * abs(early_h), phase_first5_deg=np.angle(early_h, deg=True),
        gain_cycles6to15_ms=1000 * abs(late_h), phase_cycles6to15_deg=np.angle(late_h, deg=True),
        gain_diff_pct=100 * (abs(ratio) - 1), phase_diff_deg=np.angle(ratio, deg=True),
        gain_diff_p025_pct=gain_lo, gain_diff_p975_pct=gain_hi,
        phase_diff_p025_deg=phase_lo, phase_diff_p975_deg=phase_hi,
        resampled_fraction_within_20pct_15deg=np.mean((abs(gain_difference) <= 20) & phase_within),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--otsubo-source", type=Path, default=SOURCE)
    args = parser.parse_args()
    rng = np.random.default_rng(20261220)
    rows = [compare(args.source, subject, frequency, trials, rng)
            for subject in ("mura", "kai") for frequency, trials in TRIALS.items()]
    rows.append(compare(args.otsubo_source, "otsubo", .2, range(10, 15), rng))
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / "target_com" / "bootstrap_first5.csv", index=False, float_format="%.8g", encoding="utf-8-sig")
    print(frame.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
