"""FRF convergence and acceleration-model fit for the 15 December pilot.

Average stimulus-aligned waveforms across trials, then pool the fitted
input/output cross-products across cycles (H1).
The chronological windows describe the observed response. The moving-block
bootstrap describes sampling variability conditional on this three-trial mean,
using the full sequence of averaged cycles as its resampling source. The radius
is the 95th percentile distance from the mean of the complex bootstrap draws.
The acceleration model is H = -j * omega * gamma, with gamma >= 0.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "1211_seguchi_repeats"))
from analyze_target_com import RATE, SOURCE, fit, load, plt, target_signal

FREQUENCY = 0.1
OMEGA = 2 * np.pi * FREQUENCY
CYCLES = 10
TRIALS = (26, 27, 28)
RESAMPLES = 20_000


def frf(u, y):
    return np.sum(y * u.conj()) / np.sum(abs(u) ** 2)


def metrics(h):
    signed_gamma = -h.imag / OMEGA
    gamma = np.maximum(0, signed_gamma)
    return dict(real_ms=1000 * h.real, imag_ms=1000 * h.imag,
                gain_ms=1000 * abs(h), phase_deg=np.angle(h, deg=True),
                target_amplitude_mm=200 * abs(h), signed_gamma_s2=signed_gamma,
                gamma_s2=gamma, model_residual_ms=1000 * abs(h + 1j * OMEGA * gamma))


def fit_cycles(time, visual, target):
    cycles = []
    for start in np.arange(CYCLES) / FREQUENCY:
        use = (time >= start) & (time < start + 1 / FREQUENCY)
        coeff, _, r2, _ = fit(time[use], visual[use], target[use], FREQUENCY)
        if not np.isfinite(coeff).all() or r2[0] < .999 or not np.isclose(abs(coeff[0]), .2, rtol=.005):
            raise ValueError(f"Unexpected harmonic input or target at t={start:g}")
        cycles.append(coeff)
    return np.array(cycles)


def load_coefficients():
    folders = sorted(SOURCE.glob("20261215_*ap_single_sine_20cm_s_0.1hz_10cycles_*"))
    duration = CYCLES / FREQUENCY
    time = np.arange(-8 * RATE, int((duration + 8) * RATE)) / RATE
    coefficients, waveforms = [], []
    for trial, folder in zip(TRIALS, folders, strict=True):
        meta, (ct, com, qt, velocity, *_) = load(folder)
        block, = meta["stimulus"]["frequency_blocks"]
        if (meta["participant"]["trial_number"] != trial or block["frequency_hz"] != FREQUENCY
                or block["analysis_interval_s"] != [0, duration]):
            raise ValueError(f"Unexpected stimulus metadata for trial {trial}")
        if max(np.diff(ct).max(), np.diff(qt).max(), qt[0]) > .05 or qt[-1] < duration:
            raise ValueError(f"Incomplete synchronized signals for trial {trial}")

        # Keep pre- and post-stimulus data for the existing offline COM inverse.
        visual = np.interp(time, qt, velocity, left=0)
        target = target_signal(meta, time, ct, com)
        com = np.interp(time, ct, com)
        coefficients.append(fit_cycles(time, visual, target))
        waveforms.append((visual, target, com))
    visual, target, com = np.mean(waveforms, axis=0)
    averaged = fit_cycles(time, visual, target)
    use = (time >= 0) & (time < duration)
    whole_window = fit(time[use], visual[use], target[use], FREQUENCY)[0]
    raw_com = fit(time[use], visual[use], com[use], FREQUENCY)[0]
    waveform = pd.DataFrame(dict(time_s=time[use], mean_visual_m_s=visual[use],
                                 mean_target_com_m=target[use], mean_estimated_com_m=com[use]))
    return np.array(coefficients), averaged, whole_window, raw_com, waveform


def bootstrap(u, y, n, block, rng):
    """Sample noncircular blocks of the mean waveform's paired coefficients."""
    cross, power = u.conj() * y, abs(u) ** 2
    lengths = np.minimum(block, n - np.arange(0, n, block))
    size = (RESAMPLES, len(lengths), 1)
    starts = rng.integers(0, (CYCLES - lengths + 1)[:, None], size=size)
    idx = (starts + np.arange(block))[..., np.arange(block) < lengths[:, None]]
    return cross[idx].sum(axis=1) / power[idx].sum(axis=1)


def save_figure(out, prefix, intervals, sample, ref):
    plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), layout="constrained")
    blue, orange = "#174a70", "#ab521f"
    gain, plane, precision, gamma = axes.flat
    n = prefix.n.to_numpy()
    for field, color, label in [("gain_ms", blue, "先頭から累積"),
                                ("cycle_gain_ms", "#8796a1", "各周期のみ")]:
        gain.plot(n, prefix[field], "o-", color=color, label=label, ms=4)
    gain.set(ylabel="FRFゲイン [ms]", ylim=(0, None))
    gain.legend(frameon=False)

    plane.scatter(1000 * sample[::10].real, 1000 * sample[::10].imag, s=5, alpha=.12,
                  color=blue, label="10周期の再抽出（2周期ブロック）")
    plane.plot(prefix.real_ms, prefix.imag_ms, "o-", ms=3, color=orange, label="累積FRF")
    for k, dx, dy in [(1, -39, -2), (4, 4, -13), (7, 9, 7), (10, -22, -12)]:
        row = prefix.iloc[k - 1]
        plane.annotate(f"{k}周期", (row.real_ms, row.imag_ms), xytext=(dx, dy),
                       textcoords="offset points", fontsize=8, color=orange)
    plane.scatter(0, 0, marker="+", color="#212b36", s=70, zorder=4)
    plane.axhline(0, c="#cbd4db", lw=.7)
    plane.axvline(0, c="#cbd4db", lw=.7)
    plane.set(xlabel="実部 [ms]", ylabel="虚部 [ms]", aspect="equal")
    plane.legend(frameon=False, fontsize=8, loc="best")

    for block, color in [(1, "#8996a1"), (2, blue), (3, orange)]:
        data = intervals[intervals.block_cycles == block]
        precision.plot(n, data.complex_radius95_ms, "o-", ms=3, color=color, label=f"{block}周期ブロック")
    precision.axhline(1000 * abs(ref), color="#333333", linestyle="--", lw=1, label="全10周期のゲイン")
    precision.set(ylabel="複素FRFのばらつき [ms]（95%半径）", ylim=(0, None))
    precision.legend(frameon=False, fontsize=8)

    data = intervals[intervals.block_cycles == 2]
    gamma.fill_between(n, 1000 * data.signed_gamma_lo95_s2, 1000 * data.signed_gamma_hi95_s2,
                       color="#cddfeb", label="再抽出の中央95%")
    gamma.plot(n, 1000 * prefix.signed_gamma_s2, "o-", ms=4, color=blue, label="累積・符号自由")
    gamma.plot(n, 1000 * prefix.gamma_s2, "x", ms=6, color=orange, label="累積・非負制約")
    gamma.axhline(0, color="#8f9aa5", linewidth=.8)
    gamma.set(ylabel=r"加速度係数 [$10^{-3}$ s²]")
    gamma.legend(frameon=False, fontsize=8)
    for ax in (gain, precision, gamma):
        ax.set(xticks=n, xlabel="1試行あたりの周期数")
    for ax in axes.flat:
        ax.grid(alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("12/15  0.1 Hz  ｜  3試行の平均波形から推定したFRF", fontsize=15)
    fig.savefig(out / "convergence.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "research_sync/results/1215_0p1Hz_mean_waveform")
    out = parser.parse_args().output
    individual, averaged, whole_window, raw_com, waveform = load_coefficients()
    u, y = averaged.T
    ref = frf(u, y)
    cycles, windows, intervals = [], [], []
    for j, (visual, target) in enumerate(averaged, 1):
        cycles.append(dict(cycle=j, visual_amplitude_m_s=abs(visual), **metrics(target / visual)))
    for first in range(CYCLES):
        for end in range(first + 1, CYCLES + 1):
            h = frf(u[first:end], y[first:end])
            windows.append(dict(first_cycle=first + 1, last_cycle=end, n=end-first, **metrics(h),
                                complex_diff_vs_full_ms=1000 * abs(h-ref),
                                phase_diff_vs_full_deg=np.angle(h/ref, deg=True)))

    rng = np.random.default_rng(20261215)
    for n in range(1, CYCLES + 1):
        for block in (1, 2, 3):
            samples = bootstrap(u, y, n, block, rng)
            quantities = metrics(samples)
            lo, hi = np.quantile([quantities["gain_ms"], quantities["signed_gamma_s2"],
                                  quantities["gamma_s2"]], [.025, .975], axis=1)
            intervals.append(dict(n=n, block_cycles=block, gain_lo95_ms=lo[0], gain_hi95_ms=hi[0],
                                  signed_gamma_lo95_s2=lo[1], signed_gamma_hi95_s2=hi[1],
                                  gamma_lo95_s2=lo[2], gamma_hi95_s2=hi[2],
                                  complex_radius95_ms=1000 * np.quantile(abs(samples-samples.mean()), .95),
                                  negative_signed_gamma_fraction=np.mean(quantities["signed_gamma_s2"] < 0)))
            if n == CYCLES and block == 2:
                sample = samples

    windows, intervals = pd.DataFrame(windows), pd.DataFrame(intervals)
    prefix = windows[windows.first_cycle == 1].copy()
    prefix["cycle_gain_ms"] = windows[windows.n == 1].gain_ms.to_numpy()
    checks = [dict(case="mean_target_cyclewise_h1", **metrics(ref)),
              dict(case="mean_target_one_100s_fit", **metrics(frf(*whole_window))),
              dict(case="mean_estimated_com_one_100s_fit", **metrics(frf(*raw_com))),
              dict(case="pooled_trial_cycle_h1", **metrics(frf(*np.moveaxis(individual, -1, 0))))]
    for i, trial in enumerate(TRIALS):
        keep = np.arange(len(TRIALS)) != i
        checks.extend([dict(case=f"trial_{trial:03}", **metrics(frf(*individual[i].T))),
                       dict(case=f"leave_out_{trial:03}", **metrics(frf(*individual[keep].mean(axis=0).T)))])
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [("per_cycle", pd.DataFrame(cycles)), ("frf_windows", windows),
                       ("bootstrap", intervals), ("sensitivity", pd.DataFrame(checks)),
                       ("mean_waveform", waveform)]:
        data.to_csv(out / f"{name}.csv", index=False, float_format="%.10g")
    save_figure(out, prefix, intervals, sample, ref)


if __name__ == "__main__":
    main()
