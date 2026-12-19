"""Average the eight COM waveforms, inspect settling, then bootstrap cycles."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pilot import CYCLES, FREQUENCY, HERE, RATE, RESAMPLES, SOURCE, fit_cycles, load, plt

TRIALS = tuple(range(30, 38))
PERIOD = 1 / FREQUENCY
GAIN_TOL_PCT = 20
PHASE_TOL_DEG = 15
MIN_STEADY_CYCLES = 3


def average_waveforms():
    duration = CYCLES * PERIOD
    time = np.arange(round(duration * RATE)) / RATE
    inputs, outputs, quality = [], [], []
    for trial in TRIALS:
        folder, = SOURCE.glob(f"20261219_*ap_single_sine_20cm_s_0.2hz_15cycles_{trial:03}")
        meta, (ct, com, qt, velocity, *_) = load(folder)
        stimulus = meta["stimulus"]
        block, = stimulus["frequency_blocks"]
        if (meta["participant"]["trial_number"] != trial or block["frequency_hz"] != FREQUENCY
                or block["analysis_interval_s"] != [0, duration]
                or stimulus["scene"]["environment"] != "dot_room"):
            raise ValueError(f"Unexpected stimulus metadata for trial {trial}")
        raw = pd.read_csv(folder / f"{folder.name}_combalance.csv",
                          usecols=["sample_index", "pc_after_block_read_s"])
        quest_gap = np.diff(qt).max()
        com_gap = np.diff(ct).max()
        pc_gap = np.diff(raw.pc_after_block_read_s).max()
        if (max(quest_gap, com_gap, pc_gap) > .05 or not (0 <= qt[0] <= .05)
                or qt[-1] < duration or not (ct[0] <= 0 and ct[-1] >= duration)
                or not np.all(np.diff(raw.sample_index) == 1)):
            raise ValueError(f"Incomplete synchronized signals for trial {trial}")
        inputs.append(np.interp(time, qt, velocity, left=0))
        outputs.append(np.interp(time, ct, com))
        quality.append(dict(trial=trial, eye_height_m=stimulus["eye_height_m"],
                            quest_max_gap_ms=1000 * quest_gap, com_max_gap_ms=1000 * com_gap,
                            pc_receipt_max_gap_ms=1000 * pc_gap))
    return time, np.mean(inputs, axis=0), np.mean(outputs, axis=0), pd.DataFrame(quality)


def response(cross, power):
    return cross.sum(axis=-1) / power.sum(axis=-1)


def display_phase(h):
    # Put the wraparound away from the measured response near −180°.
    return -180 + np.angle(-h, deg=True)


def differences(h, reference):
    ratio = h / reference
    return 100 * (abs(ratio) - 1), np.angle(ratio, deg=True)


def within_limits(gain_pct, phase_deg):
    return (abs(gain_pct) <= GAIN_TOL_PCT) & (abs(phase_deg) <= PHASE_TOL_DEG)


def settling_table(cross, power):
    rows = []
    for first in range(1, CYCLES - MIN_STEADY_CYCLES + 2):
        tail_cross, tail_power = cross[first - 1:], power[first - 1:]
        reference = response(tail_cross, tail_power)
        gain, phase = differences(tail_cross / tail_power, reference)
        rows.append(dict(first_cycle=first, first_time_s=(first - 1) * PERIOD,
                         last_cycle=CYCLES, reference_gain_ms=1000 * abs(reference),
                         reference_phase_deg=display_phase(reference), max_gain_diff_pct=max(abs(gain)),
                         max_phase_diff_deg=max(abs(phase)), within_tolerance=within_limits(gain, phase).all()))
    return pd.DataFrame(rows)


def bootstrap_cycles(cross, power, first):
    """Resample paired input/output contributions from cycles of the averaged waveform."""
    cross, power = cross[first - 1:], power[first - 1:]
    reference = response(cross, power)
    rng = np.random.default_rng(20261219)
    rows = []
    for n in range(1, len(cross) + 1):
        indices = rng.integers(0, len(cross), (RESAMPLES, n))
        samples = response(cross[indices], power[indices])
        gain_error, phase_error = differences(samples, reference)
        gain_lo, gain_median, gain_hi = 1000 * np.quantile(abs(samples), [.025, .5, .975])
        phase_lo, phase_median, phase_hi = display_phase(reference) + np.quantile(phase_error, [.025, .5, .975])
        rows.append(dict(n=n, source_first_cycle=first, source_last_cycle=CYCLES,
                         reference_gain_ms=1000 * abs(reference), reference_phase_deg=display_phase(reference),
                         gain_lo95_ms=gain_lo, gain_median_ms=gain_median, gain_hi95_ms=gain_hi,
                         phase_lo95_deg=phase_lo, phase_median_deg=phase_median, phase_hi95_deg=phase_hi,
                         gain_abs_diff_p95_pct=np.quantile(abs(gain_error), .95),
                         phase_abs_diff_p95_deg=np.quantile(abs(phase_error), .95),
                         fraction_within_both=within_limits(gain_error, phase_error).mean()))
    return pd.DataFrame(rows)


def plot_cycles(out, time, com, cycles):
    fig, (wave, gain, phase) = plt.subplots(3, 1, figsize=(10.5, 7.6), layout="constrained",
                                           gridspec_kw={"height_ratios": [1.35, 1, 1]})
    fig.suptitle("0.2 Hz　8試行の重心波形を平均してからFRFを推定", fontsize=16)
    blue = "#185985"
    wave.plot(time, 1000 * (com - com.mean()), color=blue, lw=1.1)
    wave.set(title="刺激開始でそろえた平均波形", ylabel="前後の重心変位 [mm]", xlabel="刺激開始からの時間 [s]",
             xlim=(0, CYCLES * PERIOD), xticks=np.arange(CYCLES + 1) * PERIOD)
    gain.plot(cycles.cycle, cycles.gain_ms, "o-", color=blue, ms=5)
    gain.set(title="平均波形のゲインと位相を1周期ずつ推定", ylabel="ゲイン [ms]", ylim=(0, None))
    phase.plot(cycles.cycle, cycles.phase_deg, "o-", color=blue, ms=5)
    phase.set(ylabel="位相 [°]", xlabel="刺激開始からの周期番号")
    for ax in (gain, phase):
        ax.set(xlim=(.5, CYCLES + .5), xticks=cycles.cycle)
    for ax in (wave, gain, phase):
        ax.set_axisbelow(True)
        ax.grid(alpha=.22)
    fig.savefig(out / "cycles.png", dpi=165)
    plt.close(fig)


def plot_bootstrap(out, boot, first):
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.9), sharex=True, layout="constrained")
    fig.suptitle(f"第{first}〜{CYCLES}周期から復元抽出したFRF", fontsize=15)
    for ax, metric, unit, tolerance in zip(axes, ("gain", "phase"), ("ms", "deg"),
                                          (GAIN_TOL_PCT / 100, PHASE_TOL_DEG)):
        ref = boot[f"reference_{metric}_{unit}"].iloc[0]
        half_width = tolerance * ref if metric == "gain" else tolerance
        ax.axhspan(ref - half_width, ref + half_width, color="#dcece4", label="暫定許容範囲")
        ax.axhline(ref, color="#426252", lw=1, ls="--", label="抽出元全体のFRF")
        ax.fill_between(boot.n, boot[f"{metric}_lo95_{unit}"], boot[f"{metric}_hi95_{unit}"],
                        color="#b8d7eb", alpha=.85, label="再抽出結果の中央95%")
        ax.plot(boot.n, boot[f"{metric}_median_{unit}"], "o-", color="#185985", ms=3.5, label="中央値")
        ax.set_axisbelow(True)
        ax.grid(alpha=.22)
    axes[0].set(ylabel="ゲイン [ms]")
    axes[0].legend(loc="upper right", frameon=False, fontsize=8, ncols=2)
    axes[1].set(ylabel="位相 [°]", xlabel="復元抽出する周期数", xticks=boot.n)
    fig.savefig(out / "bootstrap.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "pilot1_8trials")
    out = parser.parse_args().output
    time, visual, com, quality = average_waveforms()
    u, y = fit_cycles(time, visual, com).T
    cross, power = y * u.conj(), abs(u) ** 2
    h = cross / power
    cycle = np.arange(1, CYCLES + 1)
    cycles = pd.DataFrame(dict(cycle=cycle, start_s=(cycle - 1) * PERIOD, end_s=cycle * PERIOD,
                               gain_ms=1000 * abs(h), phase_deg=display_phase(h),
                               real_ms=1000 * h.real, imag_ms=1000 * h.imag))
    settling = settling_table(cross, power)
    candidates = settling.loc[settling.within_tolerance, "first_cycle"]
    waveform = pd.DataFrame(dict(time_s=time, mean_visual_m_s=visual, mean_com_m=com))
    out.mkdir(parents=True, exist_ok=True)
    for name, table in [("mean_waveform", waveform), ("cycle_frf", cycles), ("settling", settling),
                        ("quality", quality)]:
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.9g", encoding="utf-8-sig")
    plot_cycles(out, time, com, cycles)

    if candidates.empty:
        print("No steady-state onset identified. Cycle bootstrap skipped.")
        return
    first = int(candidates.iloc[0])
    boot = bootstrap_cycles(cross, power, first)
    boot.to_csv(out / "bootstrap.csv", index=False, float_format="%.9g", encoding="utf-8-sig")
    print(f"Steady-state onset at cycle {first}. Excluded cycles: {first - 1}.")
    plot_bootstrap(out, boot, first)


if __name__ == "__main__":
    main()
