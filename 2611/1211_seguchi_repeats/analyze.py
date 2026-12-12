"""Reproduce the 11 December stepped-sine repeatability analysis."""

from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "261130"))
from analyze_1208_com import fit, plt
from plot_grid_ap_com import RATE, SOURCE, read_signals, source_file

plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
TRIALS = np.arange(10)
REST = "20261208_seguchi_100s_rest_008"
BASELINE = (-8, -1)
SHORT_BASELINE = (-3, -1)


def load(folder):
    meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))
    if meta["termination"] != "complete" or meta["participant"]["subject"] != "seguchi":
        raise ValueError(f"Unexpected trial: {folder.name}")
    return meta, read_signals(folder, meta)


def h1(u, y):
    cross = np.mean(y * u.conj(), axis=-2)
    power = np.mean(abs(u) ** 2, axis=-2)
    coherence = abs(cross) ** 2 / (power * np.mean(abs(y) ** 2, axis=-2))
    return cross / power, coherence


def save(frame, name):
    frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.9g", encoding="utf-8-sig")


def decorate(axes):
    for ax in np.ravel(axes):
        ax.grid(alpha=.26)
        ax.set_axisbelow(True)


def plot_waveforms(t, u, y, short, blocks):
    fig, (stim, overlay, means, sensitivity) = plt.subplots(
        4, 1, sharex=True, figsize=(12, 9.5), layout="constrained",
        gridspec_kw={"height_ratios": [1, 2, 2, 1.7]},
    )
    fig.suptitle("瀬口 10試行のAP方向の推定COM変位", fontsize=15)
    for block in blocks:
        a, b = block["analysis_interval_s"]
        for ax in (stim, overlay, means, sensitivity):
            ax.axvspan(a, b, color="#f0f5fa", zorder=0)
        stim.text((a + b) / 2, .95, f'{block["frequency_hz"]:.1f} Hz',
                  transform=stim.get_xaxis_transform(), ha="center", va="top")
    stim.plot(t, u * 1000, color="#415869", lw=.85)
    stim.set(ylim=(-90, 130), ylabel="刺激変位 [mm]")
    overlay.plot(t, np.delete(y, 4, axis=0).T * 1000, color="#8ba2b1", lw=.65, alpha=.65)
    overlay.plot(t, y[4] * 1000, color="#bc641c", lw=.85, label="試行005")
    overlay.plot(t, y.mean(axis=0) * 1000, color="#123c6d", lw=1.25, label="10試行平均")
    for n, color in [(1, "#78838c"), (3, "#c17629"), (5, "#198270"), (10, "#123c6d")]:
        means.plot(t, y[:n].mean(axis=0) * 1000, label=f"N = {n}", color=color,
                   lw=1.45 if n == 10 else .85, alpha=.85)
    sensitivity.plot(t, y.mean(axis=0) * 1000, color="#123c6d", label="−8〜−1 sを基線")
    sensitivity.plot(t, short.mean(axis=0) * 1000, color="#198270", label="−3〜−1 sを基線")
    sensitivity.plot(t, np.delete(y, 4, axis=0).mean(axis=0) * 1000, color="#bc641c", ls="--",
                     label="−8〜−1 sを基線・005を除外")
    sensitivity.set(xlabel="刺激開始からの時間 [s]", xlim=(-8, 154))
    for ax in (overlay, means, sensitivity):
        ax.set_ylabel("推定COM変位 [mm]")
        ax.legend(loc="upper right", ncols=4)
    decorate((stim, overlay, means, sensitivity))
    fig.savefig(OUT / "com_waveforms.png", dpi=155)
    plt.close(fig)


def plot_frf(f, responses, coherence, summary, *, destination=OUT, target_com=False):
    fig, axes = plt.subplots(3, 2, figsize=(11.7, 8.8), layout="constrained")
    title = "視覚速度 → 目標重心変位（各周波数の後半3周期）" if target_com else "段階正弦波の周波数応答と試行数の影響"
    fig.suptitle(title, fontsize=15)
    gain, phase, coh = axes[:, 0]
    reference_phase = np.rad2deg(np.unwrap(np.angle(responses["all"])))
    groups = [
        ("all", "全10試行", "#123c6d", "o"),
        ("early", "前半5試行", "#bc641c", "^"),
        ("late", "後半5試行", "#1a806e", "s"),
    ]
    if not target_com:
        groups.append(("last4", "全10試行・先頭1周期を除外", "#637280", "x"))
    for key, label, color, marker in groups:
        h = responses[key]
        gain.plot(f, abs(h), marker=marker, label=label, color=color, lw=1.2)
        displayed_phase = reference_phase + np.angle(h / responses["all"], deg=True)
        phase.plot(f, displayed_phase, marker=marker, ls="none", color=color)
        coh.plot(f, coherence[key], marker=marker, color=color, lw=1.2)
    gain.legend(fontsize=8)
    gain.set(ylabel="ゲイン [s]" if target_com else "ゲイン [m/m]", title="時系列順の比較")
    phase.set_ylabel("位相 [deg]")
    if not target_com:
        phase.set(ylim=(-202, -83), yticks=[-200, -180, -160, -140, -120, -100])
        phase.axhline(-180, color="#637280", ls="--", lw=.7)
    coh.set(ylabel="試行間コヒーレンス", ylim=(-.035, 1.035))
    for ax in axes[:, 0]:
        ax.set(xticks=f, xlim=(.075, .525))
    coh.set_xlabel("提示周波数 [Hz]")
    fields = [
        ("gain_error_db_p90", "ゲイン差の絶対値 [dB]"),
        ("phase_error_deg_p90", "位相差の絶対値 [deg]"),
        ("complex_error_relative_p90", "複素FRFの相対差"),
    ]
    for ax, (field, label) in zip(axes[:, 1], fields):
        for freq, z in summary.groupby("frequency_hz"):
            ax.plot(z.n, z[field], marker=".", label=f"{freq:.1f} Hz")
        ax.set(ylabel=label, xticks=range(1, 11), ylim=(0, None))
    axes[0, 1].set_title("全10試行との差の90パーセンタイル")
    axes[0, 1].legend(ncols=3, fontsize=8)
    axes[-1, 1].set_xlabel("選んだ試行数")
    decorate(axes)
    fig.savefig(destination / "frf_repeatability.png", dpi=155)
    plt.close(fig)


def rest_comparison(frequencies, blocks, signal_amplitude):
    meta, (t, y, qt, _, u, _, _) = load(SOURCE / REST)
    if meta["stimulus"]["condition"] != "pilot_rest" or np.max(abs(u)) > 1e-8:
        raise ValueError("Reference recording has visual motion")
    rows = []
    for f, block, signal in zip(frequencies, blocks, signal_amplitude):
        a, b = block["analysis_interval_s"]
        # Overlapping same-length windows are descriptive, not independent trials.
        for start in range(int(np.floor(min(t[-1], qt[-1]) - (b - a))) + 1):
            time = start + np.arange(round((b - a) * RATE)) / RATE
            z, _, _, _ = fit(time, np.cos(2 * np.pi * f * time), np.interp(time, t, y), f)
            rows.append(dict(frequency_hz=f, start_s=start, duration_s=b - a,
                             rest_amplitude_mm=1000 * abs(z[1]), evoked_amplitude_mm=1000 * signal))
    frame = pd.DataFrame(rows)
    save(frame, "rest_windows")
    fig, ax = plt.subplots(figsize=(8.7, 4.4), layout="constrained")
    ax.boxplot([d.rest_amplitude_mm for _, d in frame.groupby("frequency_hz")],
               positions=frequencies, widths=.042, showfliers=False)
    p90 = frame.groupby("frequency_hz").rest_amplitude_mm.quantile(.9)
    ax.plot(frequencies, p90, "x", color="#bc641c", label="静止窓の90パーセンタイル")
    ax.plot(frequencies, 1000 * signal_amplitude, "D-", color="#123c6d", label="12/11 刺激同期成分（10試行）")
    ax.set(title="12/08の静止立位と12/11の刺激同期成分",
           xlabel="周波数 [Hz]", ylabel="推定COMの正弦成分振幅 [mm]",
           xlim=(.055, .545), xticks=frequencies, xticklabels=[f"{f:.1f}" for f in frequencies])
    ax.legend()
    decorate(ax)
    fig.savefig(OUT / "rest_comparison.png", dpi=155)
    plt.close(fig)
    return frame


def main():
    folders = sorted(SOURCE.glob("20261211_seguchi_ap_stepped_sine_5cm_s_5cycles_up_*"))
    if len(folders) != 10:
        raise ValueError(f"Expected ten saved trials, found {len(folders)}")
    loaded = [load(folder) for folder in folders]
    stimulus = loaded[0][0]["stimulus"]
    blocks = stimulus["frequency_blocks"]
    f = np.array([b["frequency_hz"] for b in blocks])
    if [m["participant"]["trial_number"] for m, _ in loaded] != list(TRIALS + 1):
        raise ValueError("Unexpected trial numbers")
    starts = [m["pc_commands"][0]["pc_monotonic_s"] for m, _ in loaded]
    if not np.all(np.diff(starts) > 0):
        raise ValueError("Trial IDs are not chronological")
    for m, _ in loaded:
        s = m["stimulus"]
        if any(s[key] != stimulus[key] for key in ("frequency_blocks", "scene", "condition", "cycles_per_frequency")):
            raise ValueError("Mixed stimulus conditions")
    duration = stimulus["duration_s"]
    t = np.arange(BASELINE[0] * RATE, int((duration + 9) * RATE) + 1) / RATE
    waveforms, inputs, coefficients, manifest, fits = [], [], [], [], []
    for trial, (folder, (meta, (ct, com, qt, _, displacement, _, _))) in enumerate(zip(folders, loaded), 1):
        if ct[0] > t[0] or ct[-1] < t[-1] or max(np.diff(qt)) > .05 or max(np.diff(ct)) > .05:
            raise ValueError(f"Missing samples in {folder.name}")
        raw = np.interp(t, ct, com)
        base_samples = raw[(t >= BASELINE[0]) & (t < BASELINE[1])]
        baseline = base_samples.mean()
        y = raw - baseline
        u = np.interp(t, qt, displacement, left=0)
        waveforms.append(y)
        inputs.append(u)
        manifest.append(dict(trial=trial, name=folder.name, trial_id=meta["trial_id"], pc_command_s=starts[trial - 1],
                             baseline_mm=1000 * baseline, pre_rms_mm=1000 * base_samples.std(),
                             max_quest_gap_ms=1000 * max(np.diff(qt)),
                             mass_kg=meta["weight_estimate"]["body_mass_kg"]))
        trial_coefficients = []
        for skip in (0, 1):
            block_coefficients = []
            for block in blocks:
                freq = block["frequency_hz"]
                start, end = block["analysis_interval_s"]
                k = (t >= start + skip / freq) & (t < end)
                z, ratio, r2, _ = fit(t[k], u[k], y[k], freq)
                if r2[0] < .999 or not np.isclose(abs(z[0]), block["displacement_amplitude_m"], rtol=.005):
                    raise ValueError(f"Unexpected visual input in {folder.name} at {freq} Hz")
                block_coefficients.append(z)
                fits.append(dict(trial=trial, frequency_hz=freq, skipped_cycles=skip,
                                 input_real_m=z[0].real, input_imag_m=z[0].imag,
                                 com_real_m=z[1].real, com_imag_m=z[1].imag, gain=abs(ratio),
                                 phase_deg=np.angle(ratio, deg=True), com_partial_r2=r2[1]))
            trial_coefficients.append(block_coefficients)
        coefficients.append(trial_coefficients)
    u, y = np.moveaxis(np.array(coefficients), -1, 0)
    u4, y4 = u[:, 1], y[:, 1]
    u, y = u[:, 0], y[:, 0]
    response, coherence = {}, {}
    for key, ix in [("all", slice(None)), ("early", slice(5)), ("late", slice(5, 10))]:
        response[key], coherence[key] = h1(u[ix], y[ix])
    response["last4"], coherence["last4"] = h1(u4, y4)
    early4, _ = h1(u4[:5], y4[:5])
    late4, _ = h1(u4[5:], y4[5:])
    ref = response["all"]
    ratio_of_means = y.mean(axis=0) / u.mean(axis=0)
    delta = response["late"] - response["early"]
    phase_delta = np.angle(response["late"] / response["early"], deg=True)
    gain_delta = 20 * np.log10(abs(response["late"] / response["early"]))

    waves = np.asarray(waveforms)
    short = waves - waves[:, (t >= SHORT_BASELINE[0]) & (t < SHORT_BASELINE[1])].mean(axis=1, keepdims=True)
    active = (t >= 0) & (t < duration)
    wave_active = waves[:, active]
    gram = wave_active @ wave_active.T / wave_active.shape[1]
    subsets, dispersion, wave_dispersion = [], [], []
    scale = (y / u).std(axis=0)
    for n in range(1, 11):
        ix = np.array(list(combinations(TRIALS, n)))
        h, _ = h1(u[ix], y[ix])
        rel = h / ref
        gain_err = abs(20 * np.log10(abs(rel)))
        phase_err = abs(np.angle(rel, deg=True))
        complex_err = abs(rel - 1)
        for j, freq in enumerate(f):
            dispersion.append(dict(n=n, combinations=len(ix), frequency_hz=freq,
                                   gain_error_db_p90=np.quantile(gain_err[:, j], .9),
                                   phase_error_deg_p90=np.quantile(phase_err[:, j], .9),
                                   complex_error_relative_p90=np.quantile(complex_err[:, j], .9)))
        weights = np.eye(10)[ix].sum(axis=1) / n - .1
        rms = 1000 * np.sqrt(np.maximum(0, np.sum((weights @ gram) * weights, axis=1)))
        wave_dispersion.append(dict(n=n, combinations=len(ix), rms_mm_median=np.median(rms),
                                    rms_mm_p90=np.quantile(rms, .9), chronological_rms_mm=rms[0]))
        if n == 5:
            complement = np.array([np.setdiff1d(TRIALS, i) for i in ix])
            other, _ = h1(u[complement], y[complement])
            split_delta = abs(other - h)
            p = np.mean(split_delta >= abs(delta) - 1e-12, axis=0)
            split_score = np.sqrt(np.mean((split_delta / scale) ** 2, axis=1))
            overall_p = np.mean(split_score >= split_score[0] - 1e-12)
            wave_split = wave_active[:5].mean(axis=0) - wave_active[5:].mean(axis=0)
            wave_split_rms = 1000 * np.sqrt(np.mean(wave_split ** 2))
            split_wave_p = np.mean(2 * rms >= wave_split_rms - 1e-10)
        for j, indices in enumerate(ix):
            for k, freq in enumerate(f):
                subsets.append(dict(n=n, trials="-".join(f"{i+1:02}" for i in indices), frequency_hz=freq,
                                    gain=abs(h[j, k]), phase_deg=np.angle(h[j, k], deg=True),
                                    real=h[j, k].real, imag=h[j, k].imag))
    summary = pd.DataFrame(dispersion)
    groups = pd.DataFrame(dict(frequency_hz=f, early_to_late_gain_db=gain_delta,
                               early_to_late_phase_deg=phase_delta, partition_p_descriptive=p,
                               four_cycle_early_to_late_gain_db=20 * np.log10(abs(late4 / early4)),
                               four_cycle_early_to_late_phase_deg=np.angle(late4 / early4, deg=True),
                               skip_first_cycle_gain_change_db=20 * np.log10(abs(response["last4"] / ref)),
                               skip_first_cycle_phase_change_deg=np.angle(response["last4"] / ref, deg=True),
                               ratio_of_means_relative_difference=abs(ratio_of_means / ref - 1)))
    for key, values in response.items():
        groups[f"{key}_gain_m_m"] = abs(values)
        groups[f"{key}_phase_deg"] = np.angle(values, deg=True)
        groups[f"{key}_coherence"] = coherence[key]

    np.testing.assert_allclose(h1(u, (2 + 1j) * u)[0], 2 + 1j)
    np.testing.assert_allclose(h1(u, (2 + 1j) * u)[1], 1)
    assert len(subsets) == (2**10 - 1) * len(f)
    assert groups.all_coherence.between(0, 1).all()
    assert summary.loc[summary.n == 10, "complex_error_relative_p90"].max() < 1e-12
    save(pd.DataFrame(manifest), "trial_manifest")
    save(pd.DataFrame(fits), "trial_frf")
    save(pd.DataFrame(subsets), "subset_frf")
    save(groups, "group_frf")
    save(summary, "subset_dispersion")
    save(pd.DataFrame(wave_dispersion), "waveform_dispersion")
    waveform_table = dict(t_s=t, stimulus_displacement_m=np.mean(inputs, axis=0))
    waveform_table.update({f"trial_{i+1:02d}_com_m": wave for i, wave in enumerate(waves)})
    waveform_table.update({f"first_{n}_mean_com_m": waves[:n].mean(axis=0) for n in (1, 3, 5, 10)})
    waveform_table["all_mean_short_baseline_m"] = short.mean(axis=0)
    waveform_table["mean_without_005_m"] = np.delete(waves, 4, axis=0).mean(axis=0)
    save(pd.DataFrame(waveform_table), "waveforms")
    plot_waveforms(t, np.mean(inputs, axis=0), waves, short, blocks)
    plot_frf(f, response, coherence, summary)
    rest = rest_comparison(f, blocks, abs(ref * u.mean(axis=0)))
    diagnostics = dict(overall_frf_partition_p=float(overall_p), chronological_wave_split_rms_mm=wave_split_rms,
                       waveform_partition_p=float(split_wave_p),
                       wave_mean_change_without_005_mm=1000 * np.sqrt(np.mean(
                           (wave_active.mean(axis=0) - np.delete(wave_active, 4, axis=0).mean(axis=0)) ** 2)),
                       max_ratio_of_means_relative_difference=float(groups.ratio_of_means_relative_difference.max()),
                       trial_baseline_range_mm=[min(d["baseline_mm"] for d in manifest),
                                                max(d["baseline_mm"] for d in manifest)])
    (OUT / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    print(groups.round(3).to_string(index=False))
    print(summary[summary.n.isin([5, 8, 9])].round(3).to_string(index=False))
    print(pd.DataFrame(wave_dispersion).round(3).to_string(index=False))
    print(rest.groupby("frequency_hz").agg(rest_median=("rest_amplitude_mm", "median"),
          rest_p90=("rest_amplitude_mm", lambda x: x.quantile(.9)), response=("evoked_amplitude_mm", "first"))
          .round(3).to_string())
    print(diagnostics)


if __name__ == "__main__":
    main()
