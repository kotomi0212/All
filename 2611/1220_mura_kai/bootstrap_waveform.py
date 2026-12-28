"""Trial-resampling bootstrap of the five-trial mean target-COM waveform (0.2/0.4 Hz single sine; mura, kai, otsubo).

Each replicate draws 5 of the 5 trials with replacement and averages them. Outputs the pointwise 95% band of the mean
waveform and the 95% interval of the stimulus-locked amplitude/phase (sinusoid fit over all 15 cycles per trial,
complex amplitude averaged over the resampled trials; phase relative to the stimulus velocity).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import CYCLES, HERE, SOURCE, TRIALS, fit, load_waveforms, plt, stimulus_time

DRAWS = 10_000
SEED = 20261224
RECORDINGS = [(s, f, TRIALS[f]) for s in ("mura", "kai") for f in (.2, .4)]
RECORDINGS += [("otsubo", .2, range(10, 15)), ("otsubo", .4, range(11, 16))]
COLOR = "#176a78"


def per_trial_amplitude(time, waveforms, frequency):
    z = []
    for _, visual, output in waveforms:
        (u, y), _, r2, _ = fit(time, visual, output, frequency)
        if not np.isclose(abs(u), .2, rtol=.005) or r2[0] < .999:
            raise ValueError(f"Unexpected harmonic input at {frequency} Hz")
        z.append(y * np.conj(u) / abs(u))  # target amplitude [m], phase relative to stimulus velocity
    return np.array(z)


def draw_figure(out, time, waveforms, band, subject, frequency, ylim):
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7), layout="constrained")
    labels = ("刺激変位 [cm]", "刺激速度 [cm/s]", "目標重心変位 [mm]")
    scales = (100, 100, 1000)
    for i, (ax, label, scale) in enumerate(zip(axes, labels, scales)):
        values = waveforms[:, i]
        trials = ax.plot(time, scale * values.T, color=COLOR, alpha=.2, linewidth=.8)
        if i == 2:
            ax.fill_between(time, scale * band[0], scale * band[1], color=COLOR, alpha=.28, linewidth=0)
        mean, = ax.plot(time, scale * values.mean(axis=0), color=COLOR, linewidth=1.7)
        lim = scale * (1.1 * np.abs(values).max() if i < 2 else ylim)
        ax.set(ylabel=label, ylim=(-lim, lim))
        ax.set_axisbelow(True)
        ax.grid(color="#dce3eb", linewidth=.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9eacb9")
    patch = plt.matplotlib.patches.Patch(color=COLOR, alpha=.28, linewidth=0)
    axes[2].legend([trials[0], mean, patch], ["各試行", "5試行平均", "ブートストラップ95%区間（試行を復元抽出）"],
                   loc="upper right", ncols=3, fontsize=8)
    axes[2].set(xlabel="刺激開始からの時間 [s]", xlim=(0, CYCLES / frequency))
    for ext in ("png", "svg"):
        fig.savefig(out / f"{subject}_{frequency:.1f}hz.{ext}", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=HERE / "bootstrap_waveform")
    parser.add_argument("--draws", type=int, default=DRAWS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    data = {}
    for subject, frequency, trials in RECORDINGS:
        time = stimulus_time(frequency)
        waveforms = load_waveforms(args.source, subject, frequency, time, trials, target_com=True)
        if not np.isfinite(waveforms).all():
            raise ValueError(f"Nonfinite waveform: {subject}, {frequency} Hz")
        data[subject, frequency] = time, waveforms
    ylim = 1.1 * max(np.abs(w[:, 2]).max() for _, w in data.values())

    rows = []
    for (subject, frequency), (time, waveforms) in data.items():
        n = len(waveforms)
        target = waveforms[:, 2]
        weights = rng.multinomial(n, np.ones(n) / n, args.draws) / n
        band = np.quantile(weights @ target, [.025, .975], axis=0)
        z = per_trial_amplitude(time, waveforms, frequency)
        mean_z = z.mean()
        draws = weights @ z
        amplitude = 1000 * abs(draws)
        phase = np.angle(mean_z, deg=True) + np.angle(draws / mean_z, deg=True)  # unwrapped around the observed angle
        a_lo, a_hi = np.quantile(amplitude, [.025, .975])
        p_lo, p_hi = np.quantile(phase, [.025, .975])
        rows.append(dict(
            subject=subject, frequency_hz=frequency, n_trials=n, draws=args.draws,
            amplitude_mean_mm=1000 * abs(mean_z), amplitude_lo95_mm=a_lo, amplitude_hi95_mm=a_hi,
            phase_mean_deg=np.angle(mean_z, deg=True), phase_lo95_deg=p_lo, phase_hi95_deg=p_hi,
            band_mean_width_mm=1000 * np.mean(band[1] - band[0]),
            coherence_across_trials=abs(z.mean()) / np.mean(abs(z)),
        ))
        draw_figure(args.output, time, waveforms, band, subject, frequency, ylim)

    table = pd.DataFrame(rows)
    table.to_csv(args.output / "bootstrap_waveform.csv", index=False, float_format="%.8g", encoding="utf-8-sig")
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
