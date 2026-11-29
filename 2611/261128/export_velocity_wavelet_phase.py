"""Recreate the November 28 CWT coefficients and export velocity phase plots."""

import argparse
from html import escape
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pywt

matplotlib.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INPUT_POWER = ROOT / "wavelet_input_velocity"
COM_POWER = ROOT / "wavelet_velocity_com_velocity_hp0p02"
RECORDINGS = ROOT.parents[1] / "research_sync" / "recordings" / "saved"
OUTPUT = ROOT / "wavelet_velocity_phase"
WAVELET = "cmor1.5-1.0"
DT = 1 / 90
TICKS = [-180, -90, 0, 90, 180]
INPUT_POWER_FLOOR = 0.01
COM_POWER_FLOOR = 0.0001
GRAY = "#e7e9ee"


def checked_cwt(signal, time, scale_frequency, reference):
    scales = pywt.frequency2scale(WAVELET, scale_frequency * DT, precision=8)
    # The archived power arrays match the transform at precision 12.
    coefficients, frequency = pywt.cwt(
        signal - signal.mean(), scales, WAVELET, sampling_period=DT,
        method="fft", precision=12,
    )
    np.testing.assert_array_equal(time, reference["time_s"])
    np.testing.assert_allclose(frequency, reference["frequency_hz"], rtol=1e-14)
    power = np.abs(coefficients)**2
    saved_power = reference["power"]
    np.testing.assert_allclose(power, saved_power, rtol=1e-8,
                               atol=saved_power.max() * 1e-10)
    return coefficients, power


def phase_map(ax, time, frequencies, phase, visible):
    cmap = plt.get_cmap("inferno").with_extremes(bad=GRAY)
    samples = slice(None, None, 9)
    values = np.ma.array(phase[:, samples], mask=~visible[:, samples])
    mesh = ax.pcolormesh(time[samples], frequencies, values, shading="auto",
                         cmap=cmap, vmin=-180, vmax=180, rasterized=True)
    ax.set(xlim=(0, 100), ylim=(0.02, 0.6), xlabel="刺激時刻 [s]", ylabel="周波数 [Hz]")
    for edge in (10, 95):
        ax.axvline(edge, color="#52596a", ls=":", lw=0.8)
    return mesh


def add_ridge(ax, time, frequency):
    line, = ax.plot(time[::9], frequency[::9], color="white", lw=0.9)
    line.set_path_effects([path_effects.Stroke(linewidth=2, foreground="#283044"),
                           path_effects.Normal()])


def export_trial(path, overview_ax, *, plots_only):
    stem = path.name.removesuffix("_com_cwt.npz")
    label = stem.removeprefix("20261128_seguchi_100s_sweep_")
    quest = pd.read_csv(RECORDINGS / stem / f"{stem}_quest.csv")
    filtered = pd.read_csv(COM_POWER / f"{stem}_filtered_com.csv")

    with np.load(INPUT_POWER / f"{stem}_cwt.npz") as input_ref, np.load(path) as com_ref:
        input_time = input_ref["time_s"]
        com_time = com_ref["time_s"]
        frequencies = input_ref["frequency_hz"]
        input_velocity = np.interp(input_time, quest.stimulus_elapsed_s, quest.ap_velocity_m_s) * 1000
        com_velocity = np.interp(com_time, filtered.stimulus_elapsed_s, filtered.com_velocity_mm_s)
        input_cwt, input_power = checked_cwt(input_velocity, input_time, np.linspace(.02, 1, 240), input_ref)
        com_cwt, com_power = checked_cwt(com_velocity, com_time, frequencies, com_ref)

    display = frequencies <= 0.6
    input_visible = input_power >= input_power[display].max() * INPUT_POWER_FLOOR
    com_visible = com_power >= com_power[display].max() * COM_POWER_FLOOR
    time, input_idx, com_idx = np.intersect1d(input_time, com_time, return_indices=True)
    phase_difference = np.angle(com_cwt[:, com_idx] * input_cwt[:, input_idx].conj(), deg=True)
    difference_visible = input_visible[:, input_idx] & com_visible[:, com_idx]
    input_phase = np.angle(input_cwt, deg=True)
    com_phase = np.angle(com_cwt, deg=True)
    if not plots_only:
        np.savez_compressed(
            OUTPUT / f"{label}_phase.npz",
            frequency_hz=frequencies,
            input_time_s=input_time, com_time_s=com_time, difference_time_s=time,
            input_phase_deg=input_phase.astype(np.float32),
            com_phase_deg=com_phase.astype(np.float32),
            phase_difference_deg=phase_difference.astype(np.float32),
            input_visible=input_visible, com_visible=com_visible, difference_visible=difference_visible,
        )

    freq = frequencies[display]
    columns = np.arange(time.size)
    peak = input_power[display][:, input_idx].argmax(axis=0)
    ridge_frequency = freq[peak]
    ridge_valid = difference_visible[display][peak, columns]
    ridge_phase = np.where(ridge_valid, phase_difference[display][peak, columns], np.nan)
    if not plots_only:
        pd.DataFrame({
            "time_s": time,
            "stimulus_power_peak_frequency_hz": ridge_frequency,
            "phase_difference_deg": ridge_phase,
        }).to_csv(OUTPUT / f"{label}_phase_at_stimulus_peak.csv", index=False, float_format="%.8g")

    fig, axes = plt.subplots(2, 2, figsize=(13, 7), layout="constrained")
    panels = [
        (axes[0, 0], input_time, input_phase, input_visible, "刺激速度の位相"),
        (axes[0, 1], com_time, com_phase, com_visible, "COM速度の位相（HP 0.02 Hz）"),
        (axes[1, 0], time, phase_difference, difference_visible, "位相差（COM − 刺激）"),
    ]
    for ax, times, values, mask, title in panels:
        mesh = phase_map(ax, times, freq, values[display], mask[display])
        ax.set_title(title)
        fig.colorbar(mesh, ax=ax, ticks=TICKS, label="角度 [°]")
    add_ridge(axes[1, 0], time, ridge_frequency)

    ax = axes[1, 1]
    ax.scatter(time[::9], ridge_phase[::9], s=5, color="#265f83", linewidths=0)
    ax.axhline(0, color="#52596a", lw=0.8)
    for edge in (10, 95):
        ax.axvline(edge, color="#52596a", ls=":", lw=0.8)
    ax.set(title="白線上の位相差（刺激パワーが最大の周波数）", xlim=(0, 100),
           ylim=(-180, 180), yticks=TICKS, xlabel="刺激時刻 [s]", ylabel="位相差 [°]")
    ax.grid(axis="y", alpha=0.2)
    fig.suptitle(f"{label}  スイープ中のウェーブレット位相", fontsize=15)
    fig.savefig(OUTPUT / f"{label}_phase.png", dpi=150)
    plt.close(fig)

    mesh = phase_map(overview_ax, time, freq, phase_difference[display], difference_visible[display])
    add_ridge(overview_ax, time, ridge_frequency)
    overview_ax.set_title(label)
    print(f"{label}: power verified for input and COM ({time.size} common samples)", flush=True)
    return label, mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots-only", action="store_true", help="Keep the existing phase data files")
    args = parser.parse_args()
    paths = sorted(COM_POWER.glob("*_com_cwt.npz"), key=lambda p: int(p.name.split("_")[-3]))
    if len(paths) != 12:
        raise ValueError(f"Expected 12 sweep trials, found {len(paths)}")
    OUTPUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
    overview, axes = plt.subplots(4, 3, figsize=(15, 12), layout="constrained")
    links = []
    for path, ax in zip(paths, axes.flat, strict=True):
        label, mesh = export_trial(path, ax, plots_only=args.plots_only)
        stem = escape(path.name.removesuffix("_com_cwt.npz"))
        links.append(
            f'<section id="{label}"><h2>{label}</h2><p>'
            f'<a href="../{COM_POWER.name}/{stem}_velocity_com_cwt.png">対応するパワー図</a> · '
            f'<a href="{label}_phase_at_stimulus_peak.csv">白線上の位相差 CSV</a> · '
            f'<a href="{label}_phase.npz">全周波数の位相データ NPZ</a></p>'
            f'<img loading="lazy" src="{label}_phase.png" alt="{label} の位相図"></section>'
        )
    overview.suptitle("スイープ12試行の位相差（COM速度 − 刺激速度）\n"
                     "白線は刺激パワーが最大の周波数 ／ 灰色はパワーが小さい領域", fontsize=16)
    overview.colorbar(mesh, ax=axes, ticks=TICKS, shrink=.7, label="位相差 [°]（負はCOMの遅れ）")
    overview.savefig(OUTPUT / "all_12_phase_difference.png", dpi=150)
    plt.close(overview)
    (OUTPUT / "index.html").write_text(
        '<!doctype html><html lang="ja"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>刺激速度とCOM速度のウェーブレット位相</title>'
        '<style>body{max-width:1320px;margin:2rem auto;padding:0 1rem;font-family:'
        'Meiryo,sans-serif;line-height:1.65;color:#17243a}img{width:100%;height:auto}'
        'section{margin:3rem 0} a{color:#185880}</style>'
        '<h1>刺激速度とCOM速度のウェーブレット位相</h1>'
        '<p>位相差 Δφ = arg(W<sub>COM</sub> × W<sub>刺激</sub><sup>*</sup>)。'
        '0°は同位相、−90°はCOMが4分の1周期遅れ、+90°は4分の1周期進み。'
        '配色はinfernoです。−180°と+180°は同じ位相ですが、折り返しで色が切り替わります。</p>'
        '<p>白線は各時刻で刺激パワーが最大となる周波数（表示範囲 0.02〜0.6 Hz）。'
        '位相差は、刺激またはCOMのパワーが各信号の表示範囲内最大値の'
        '1%または0.01%を下回る箇所を灰色にしています。'
        '記録の両端はゼロ延長の影響があり、特に低周波では影響が広がります。</p>'
        '<p>複素Morlet cmor1.5-1.0、90 Hz、PyWavelets 1.9.0（precision=12）。'
        'COM速度は変位に0.02 Hzの'
        'ハイパスを適用して微分。各試行で再計算した複素係数の絶対値の二乗を'
        '前回保存したパワーと照合しています。</p>'
        '<h2>12試行の位相差</h2><img src="all_12_phase_difference.png" alt="全12試行の位相差">'
        + "".join(links) + '</html>', encoding="utf-8",
    )


if __name__ == "__main__":
    main()
