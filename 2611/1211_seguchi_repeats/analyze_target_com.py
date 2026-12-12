"""Visual velocity to inverse-model target COM displacement, cycles 3–5."""

from itertools import combinations

import numpy as np
import pandas as pd

from analyze import BASELINE, OUT, RATE, REST, SOURCE, decorate, fit, h1, load, plot_frf, plt
from plot_grid_ap_com import DEFAULT_DELAY
from plot_reconstructed_target_com import CUTOFF_HZ, GRAVITY, KD_NORM, KP_NORM, reconstruct

DEST = OUT / "target_com_last3"


def target_signal(meta, t, com_time, com):
    if not (com_time[0] <= t[0] and t[-1] <= com_time[-1]):
        raise ValueError("COM record does not cover the reconstruction grid")
    mass = meta["weight_estimate"]["body_mass_kg"]
    height = meta["participant"]["height_cm"] / 100
    mb, lb, jb = .978 * mass, .513 * height, .0473 * mass * height ** 2
    com = np.interp(t, com_time, com)
    target, = reconstruct(t, com, mb * GRAVITY / (jb / lb + mb * lb), DEFAULT_DELAY, orders=(0,))
    return target


def write_csv(frame, name):
    frame.to_csv(DEST / f"{name}.csv", index=False, float_format="%.9g", encoding="utf-8-sig")


def waveform_figure(t, u, y, windows):
    fig, (stim, overlay, means) = plt.subplots(
        3, 1, sharex=True, figsize=(11, 7), layout="constrained",
        gridspec_kw={"height_ratios": [1, 1.9, 1.9]},
    )
    fig.suptitle("視覚速度と逆推定した目標重心変位")
    for f, a, b in windows:
        for ax in (stim, overlay, means):
            ax.axvspan(a, b, color="#e8f0f8")
        stim.text((a + b) / 2, .96, f"{f:.1f} Hz", transform=stim.get_xaxis_transform(),
                  va="top", ha="center", fontsize=9)
    stim.plot(t, u * 1000, color="#425d70", lw=.7)
    stim.set(ylabel="視覚速度 [mm/s]", ylim=(-55, 75))
    overlay.plot(t, y.T * 1000, color="#91a6b3", lw=.7, alpha=.64)
    overlay.plot(t, y.mean(axis=0) * 1000, color="#123c6d", lw=1.3, label="全10試行平均")
    for n, color in [(1, "#737e88"), (3, "#bd661f"), (5, "#1a806e"), (10, "#123c6d")]:
        means.plot(t, y[:n].mean(axis=0) * 1000, label=f"N={n}", color=color, lw=1)
    for ax in (overlay, means):
        ax.set_ylabel("目標重心変位 [mm]")
        ax.legend(ncols=4, fontsize=8)
    means.set(xlabel="刺激開始からの時間 [s]", xlim=(-8, 150))
    decorate((stim, overlay, means))
    fig.savefig(DEST / "target_waveforms.png", dpi=155)
    plt.close(fig)


def subset_statistics(u, y, reference, windows):
    rows, details = [], []
    for n in range(1, 11):
        ix = np.array(list(combinations(range(10), n)))
        response, _ = h1(u[ix], y[ix])
        relative = response / reference
        for j, (f, _, _) in enumerate(windows):
            rows.append(dict(n=n, combinations=len(ix), frequency_hz=f,
                             gain_error_db_p90=np.quantile(abs(20 * np.log10(abs(relative[:, j]))), .9),
                             phase_error_deg_p90=np.quantile(abs(np.angle(relative[:, j], deg=True)), .9),
                             complex_error_relative_p90=np.quantile(abs(relative[:, j] - 1), .9)))
        for indices, coefficients in zip(ix, response):
            ids = "-".join(f"{i+1:02}" for i in indices)
            for (f, _, _), value in zip(windows, coefficients):
                details.append(dict(n=n, trials=ids, frequency_hz=f, gain_s=abs(value),
                                    phase_deg=np.angle(value, deg=True), real_s=value.real, imag_s=value.imag))
    return pd.DataFrame(rows), pd.DataFrame(details)


def rest_comparison(windows, response, input_amplitude):
    meta, (ct, com, _, velocity, *_) = load(SOURCE / REST)
    if meta["stimulus"]["condition"] != "pilot_rest" or not np.allclose(velocity, 0):
        raise ValueError("Reference recording has visual motion")
    t = np.arange(100 * RATE) / RATE
    target = target_signal(meta, t, ct, com)
    rows = []
    for (f, _, _), h, amplitude in zip(windows, response, input_amplitude):
        duration = 3 / f
        for start in range(5, int(np.floor(95 - duration)) + 1):
            k = (t >= start) & (t < start + duration)
            z, _, _, _ = fit(t[k], np.cos(2 * np.pi * f * t[k]), target[k], f)
            rows.append(dict(frequency_hz=f, start_s=start, duration_s=duration,
                             rest_target_amplitude_mm=1000 * abs(z[1]),
                             fitted_target_amplitude_mm=1000 * abs(h) * amplitude))
    frame = pd.DataFrame(rows)
    write_csv(frame, "rest_windows")
    return frame.groupby("frequency_hz").agg(
        rest_p90_mm=("rest_target_amplitude_mm", lambda x: x.quantile(.9)),
        fitted_target_mm=("fitted_target_amplitude_mm", "first"),
    )


def main():
    folders = sorted(SOURCE.glob("20261211_seguchi_ap_stepped_sine_5cm_s_5cycles_up_*"))
    loaded = [load(folder) for folder in folders]
    if [meta["participant"]["trial_number"] for meta, _ in loaded] != list(range(1, 11)):
        raise ValueError("Expected saved trials 001–010")
    stimulus = loaded[0][0]["stimulus"]
    blocks = stimulus["frequency_blocks"]
    windows = [(b["frequency_hz"], b["analysis_interval_s"][0] + 2 / b["frequency_hz"],
                b["analysis_interval_s"][1]) for b in blocks]
    t = np.arange(-10 * RATE, 154 * RATE) / RATE
    display = (t >= -8) & (t < 153)
    baseline = (t >= BASELINE[0]) & (t < BASELINE[1])
    masks = [(t >= a) & (t < b) for _, a, b in windows]
    if not all(abs(k.sum() / RATE * f - 3) < f / RATE + 1e-10 for k, (f, _, _) in zip(masks, windows)):
        raise ValueError("Analysis windows must each span three cycles")
    DEST.mkdir(exist_ok=True)
    coefficients, trial_rows, waveforms, inputs = [], [], [], []
    for trial, (meta, (ct, com, qt, velocity, *_)) in enumerate(loaded, 1):
        if meta["stimulus"]["frequency_blocks"] != blocks or max(np.diff(qt)) > .05 or max(np.diff(ct)) > .05:
            raise ValueError(f"Stimulus or timing mismatch in trial {trial}")
        target = target_signal(meta, t, ct, com)
        target -= target[baseline].mean()
        visual = np.interp(t, qt, velocity, left=0)
        waveforms.append(target[display])
        inputs.append(visual[display])
        block_coefficients = []
        for (f, start, end), k in zip(windows, masks):
            z, ratio, r2, _ = fit(t[k], visual[k], target[k], f)
            if r2[0] < .999 or not np.isclose(abs(z[0]), .05, rtol=.005) or not np.isfinite(z).all():
                raise ValueError(f"Unexpected fit at {f} Hz in trial {trial}")
            block_coefficients.append(z)
            trial_rows.append(dict(trial=trial, frequency_hz=f, start_s=start, end_s=end,
                                   visual_real_m_s=z[0].real, visual_imag_m_s=z[0].imag,
                                   target_real_m=z[1].real, target_imag_m=z[1].imag, gain_s=abs(ratio),
                                   phase_deg=np.angle(ratio, deg=True), target_partial_r2=r2[1]))
        coefficients.append(block_coefficients)
    u, y = np.moveaxis(np.array(coefficients), -1, 0)
    responses, coherence = {}, {}
    for key, ix in [("all", slice(None)), ("early", slice(5)), ("late", slice(5, 10))]:
        responses[key], coherence[key] = h1(u[ix], y[ix])
    f, starts, ends = np.asarray(windows).T
    change = responses["late"] / responses["early"]
    groups = pd.DataFrame(dict(frequency_hz=f, start_s=starts, end_s=ends,
                               late_early_gain_db=20 * np.log10(abs(change)),
                               late_minus_early_phase_deg=np.angle(change, deg=True)))
    splits = np.array([(0, *ix) for ix in combinations(range(1, 10), 4)])
    others = np.array([np.setdiff1d(np.arange(10), ix) for ix in splits])
    split_differences = abs(h1(u[splits], y[splits])[0] - h1(u[others], y[others])[0])
    groups["splits_at_least_as_large"] = np.sum(split_differences >= split_differences[0] - 1e-12, axis=0)
    for key, h in responses.items():
        groups[f"{key}_gain_s"] = abs(h)
        groups[f"{key}_phase_deg"] = np.angle(h, deg=True)
        groups[f"{key}_coherence"] = coherence[key]
    ref = responses["all"]
    summary, subsets = subset_statistics(u, y, ref, windows)
    assert len(subsets) == 5115 and groups.all_coherence.between(0, 1).all()
    write_csv(groups, "group_frf")
    write_csv(pd.DataFrame(trial_rows), "trial_frf")
    write_csv(summary, "subset_dispersion")
    write_csv(subsets, "subset_frf")
    waves = np.asarray(waveforms)
    visual_mean = np.mean(inputs, axis=0)
    table = dict(time_s=t[display], mean_visual_velocity_m_s=visual_mean)
    table.update({f"trial_{i+1:02d}_target_displacement_m": w for i, w in enumerate(waves)})
    table.update({f"first_{n}_mean_target_displacement_m": waves[:n].mean(axis=0) for n in (1, 3, 5, 10)})
    write_csv(pd.DataFrame(table), "waveforms")
    waveform_figure(t[display], visual_mean, waves, windows)
    plot_frf(f, responses, coherence, summary, destination=DEST, target_com=True)
    print(groups.round(4).to_string(index=False))
    print(summary[summary.n.isin([5, 8, 9])].round(3).to_string(index=False))
    print(rest_comparison(windows, ref, abs(u.mean(axis=0))).round(3))
    print(f"CP inverse: Kp={KP_NORM}, Kd={KD_NORM}, delay={DEFAULT_DELAY}, cutoff={CUTOFF_HZ}")


if __name__ == "__main__":
    main()
