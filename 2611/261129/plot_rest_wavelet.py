"""Plot complex CWT power and rectangular cell means for the 29 November rest trials."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pywt
from scipy.signal import butter, fftconvolve, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.colors import LogNorm

HERE = Path(__file__).resolve().parent
RECORDINGS = HERE.parents[1] / "research_sync" / "recordings" / "saved"
OUTPUT = HERE / "wavelet_rest_com_velocity_hp0p02"
PYWT12_OUTPUT = HERE / "wavelet_rest_com_velocity_hp0p02_pywt12"
RATE_HZ = 90
DT = 1 / RATE_HZ
WAVELET = pywt.ContinuousWavelet("cmor1.5-1.0")
TARGET_FREQUENCIES = np.linspace(0.02, 1.0, 240)
TIME_LIMIT = 100
FREQUENCY_LIMITS = (0.02, 0.6)


def load_com_velocity(folder):
    name = folder.name
    metadata = json.loads((folder / f"{name}_metadata.json").read_text(encoding="utf-8-sig"))
    stimulus = metadata["stimulus"]
    if (metadata["termination"] != "complete" or stimulus["condition"] != "pilot_rest"
            or stimulus["analysis_interval_s"] != [0, TIME_LIMIT]):
        raise ValueError(f"Expected a complete 100 s static trial: {name}")
    return load_filtered_com_velocity(folder, metadata, static=True)


def load_filtered_com_velocity(folder, metadata, *, static=False):
    return load_filtered_com_signal(folder, metadata, static=static, derivative_order=1)


def load_filtered_com_signal(folder, metadata, *, derivative_order, static=False):
    name = folder.name
    quest = pd.read_csv(folder / f"{name}_quest.csv")
    balance = pd.read_csv(folder / f"{name}_combalance.csv")
    quest_pc = quest.pc_mapped_time_s.to_numpy()
    force_pc = balance.pc_estimated_sample_time_s.to_numpy()
    quest_elapsed = quest.stimulus_elapsed_s.to_numpy()
    for source in (quest_pc, force_pc, quest_elapsed):
        if not np.isfinite(source).all() or not np.all(np.diff(source) > 0):
            raise ValueError(f"Invalid timestamps in {name}")
    if static and (not np.all(quest.ap_velocity_m_s == 0)
                   or not np.all(quest.ap_displacement_m == 0)):
        raise ValueError(f"Nonzero stimulus in {name}")

    # Retain the same Quest affine clock and COM model as the 28 November rest trials.
    slope, intercept = np.polyfit(quest_pc - quest_pc[0], quest_elapsed, 1)
    elapsed = (force_pc - quest_pc[0]) * slope + intercept
    height = metadata["participant"]["height_cm"] / 100
    mass = metadata["weight_estimate"]["body_mass_kg"]
    mb, lb, jb = 0.978 * mass, 0.513 * height, 0.0473 * mass * height**2
    origin_below = -float(metadata["device_parameters"]["FpAz0"])
    lever_arm = origin_below + jb / (mb * lb) + 0.039 * height + lb
    com_mm = 1000 * (balance.sensor_Mx_Nm - lever_arm * balance.sensor_Fy_N) / (mb * 9.80665)
    if not np.isfinite(com_mm).all() or np.max(np.diff(elapsed)) >= 0.1:
        raise ValueError(f"Invalid COM record in {name}")

    full_time = np.arange(elapsed[0], elapsed[-1], DT)
    displacement = np.interp(full_time, elapsed, com_mm)
    sos = butter(4, 0.02, btype="highpass", fs=RATE_HZ, output="sos")
    signal = sosfiltfilt(sos, displacement, padlen=min(50 * RATE_HZ, len(displacement) - 1))
    for _ in range(derivative_order):
        signal = np.gradient(signal, DT, edge_order=2)
    time = np.arange(TIME_LIMIT * RATE_HZ) * DT
    time = time[(time >= full_time[0]) & (time <= full_time[-1])]
    if not static:
        time = time[(time >= quest_elapsed[0]) & (time <= quest_elapsed[-1])]
    return time, np.interp(time, full_time, signal)


def grid_edges(first, last, width):
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Grid widths must be finite and positive")
    # Round physical boundaries to keep exact decimal edges stable.
    interior = np.round(first + np.arange(1, int(np.ceil((last - first) / width))) * width, 12)
    return np.r_[first, interior[interior < last], last]


def cell_indices(points, edges):
    """Bins are left-inclusive, with the final bin also including its upper edge."""
    return np.clip(np.searchsorted(edges, np.round(points, 12), side="right") - 1,
                   0, len(edges) - 2)


def average_cells(time, frequency, power, time_edges, frequency_edges, *, valid=None):
    """Average original linear power once per CWT sample in each rectangular cell."""
    ti = cell_indices(time, time_edges)
    fi = cell_indices(frequency, frequency_edges)
    shape = (len(frequency_edges) - 1, len(time_edges) - 1)
    ids = fi[:, None] * shape[1] + ti
    cells = np.prod(shape)
    count = np.bincount(ids.ravel(), minlength=cells)
    total = np.bincount(ids.ravel(), weights=power.ravel(), minlength=cells)
    mean = np.divide(total, count, out=np.full(cells, np.nan), where=count > 0)
    arrays = {"cell_mean_power": mean.reshape(shape), "cell_count": count.reshape(shape)}
    if valid is not None:
        valid_count = np.bincount(ids[valid], minlength=cells)
        valid_total = np.bincount(ids[valid], weights=power[valid], minlength=cells)
        valid_mean = np.divide(valid_total, valid_count, out=np.full(cells, np.nan), where=valid_count > 0)
        arrays.update(cell_coi_valid_mean_power=valid_mean.reshape(shape),
                      cell_coi_valid_count=valid_count.reshape(shape))
    return arrays


def morlet_cwt(signal, scales):
    """Evaluate the complex Morlet kernel directly on the signal's sample grid."""
    centered = signal - signal.mean()
    bandwidth = WAVELET.bandwidth_frequency
    carrier = WAVELET.center_frequency
    coefficients = np.empty((len(scales), signal.size), dtype=np.complex128)
    for i, scale in enumerate(scales):
        radius = int(np.floor(WAVELET.upper_bound * scale))
        u = np.arange(-radius, radius + 1) / scale
        wavelet = np.exp(-u**2 / bandwidth + 2j * np.pi * carrier * u)
        kernel = wavelet[::-1].conj() / np.sqrt(np.pi * bandwidth * scale)
        coefficients[i] = fftconvolve(centered, kernel, mode="same")
    return coefficients


def analyze(folder, scales, time_edges, frequency_edges, output, *, pywt12):
    time, velocity = load_com_velocity(folder)
    frequencies = TARGET_FREQUENCIES
    if pywt12:
        coefficients, returned_frequencies = pywt.cwt(
            velocity - velocity.mean(), scales, WAVELET, sampling_period=DT,
            method="fft", precision=12,
        )
        np.testing.assert_allclose(returned_frequencies, frequencies, rtol=1e-14)
    else:
        coefficients = morlet_cwt(velocity, scales)
    power = np.abs(coefficients)**2
    if not np.isfinite(power).all():
        raise ValueError(f"Nonfinite CWT power in {folder.name}")
    low, high = FREQUENCY_LIMITS
    shown = (frequencies >= low) & (frequencies <= high)
    extras = {}
    if not pywt12:
        margin = np.sqrt(WAVELET.bandwidth_frequency) * scales * DT
        distance = np.minimum(time - time[0], time[-1] - time)
        extras = {"coi_valid": distance[None, :] >= margin[:, None], "coi_margin_s": margin}
    valid = extras["coi_valid"][shown] if extras else None
    averages = average_cells(
        time, frequencies[shown], power[shown], time_edges, frequency_edges, valid=valid,
    )
    mean, count = averages["cell_mean_power"], averages["cell_count"]
    trial = folder.name.rsplit("_", 1)[1]
    np.savez_compressed(
        output / f"rest_{trial}_cwt.npz", time_s=time, frequency_hz=frequencies,
        com_velocity_mm_s=velocity, coefficients=coefficients.astype(np.complex64),
        power=power.astype(np.float32),
        time_edges_s=time_edges, frequency_edges_hz=frequency_edges,
        **averages, **extras,
    )
    fi, ti = np.indices(mean.shape)
    cells = pd.DataFrame({
        "time_start_s": time_edges[ti.ravel()], "time_end_s": time_edges[ti.ravel() + 1],
        "frequency_start_hz": frequency_edges[fi.ravel()],
        "frequency_end_hz": frequency_edges[fi.ravel() + 1],
        "mean_power": mean.ravel(), "sample_count": count.ravel(),
    })
    if valid is not None:
        cells["coi_valid_mean_power"] = averages["cell_coi_valid_mean_power"].ravel()
        cells["coi_valid_count"] = averages["cell_coi_valid_count"].ravel()
    cells.to_csv(output / f"rest_{trial}_grid.csv", index=False, float_format="%.12g")
    print(f"{trial}: {time.size} samples ({time[0]:.3f}-{time[-1]:.3f} s), {mean.shape} grid", flush=True)
    return trial, time, frequencies[shown], power[shown], mean


def plot(trials, time_edges, frequency_edges, delta_t, delta_f, output, *, pywt12):
    display_power = np.concatenate([power[power > 0] for _, _, _, power, _ in trials])
    low, high = np.percentile(display_power, [1, 99.5])
    norm = LogNorm(vmin=low, vmax=high)
    cmap = plt.get_cmap("viridis" if pywt12 else "magma").with_extremes(bad="#d0d5df")
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True, sharey=True,
                             layout="constrained")
    axes[0, 0].set_title("複素CWTのパワー")
    axes[0, 1].set_title(f"区画内の平均パワー（{delta_t:g} s × {delta_f:g} Hz）")
    coi_factor = np.sqrt(WAVELET.bandwidth_frequency) * WAVELET.center_frequency
    for (trial, time, frequency, power, mean), (raw_ax, grid_ax) in zip(trials, axes, strict=True):
        step = frequency[1] - frequency[0]
        image = raw_ax.imshow(np.ma.masked_less_equal(power, 0), origin="lower", aspect="auto",
                              interpolation="nearest", cmap=cmap, norm=norm,
                              extent=(time[0] - DT / 2, time[-1] + DT / 2,
                                      frequency[0] - step / 2, frequency[-1] + step / 2))
        grid_ax.pcolormesh(time_edges, frequency_edges, np.ma.masked_less_equal(mean, 0),
                           cmap=cmap, norm=norm, shading="flat")
        for ax in (raw_ax, grid_ax):
            if not pywt12:
                coi_frequency = np.linspace(
                    2 * coi_factor / (time[-1] - time[0]), FREQUENCY_LIMITS[1], 500,
                )
                margin = coi_factor / coi_frequency
                for boundary in (time[0] + margin, time[-1] - margin):
                    line, = ax.plot(boundary, coi_frequency, color="#aef5ff", ls="--", lw=1)
                    line.set_path_effects([patheffects.withStroke(linewidth=2.2, foreground="#192335")])
            ax.set(xlim=(0, TIME_LIMIT), ylim=FREQUENCY_LIMITS,
                   yticks=[0.02, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60],
                   xticks=np.arange(0, TIME_LIMIT + 1, 10), facecolor="#d0d5df")
        raw_ax.set_ylabel(f"試行 {trial}\n周波数 [Hz]")
    for ax in axes[-1]:
        ax.set_xlabel("静止立位開始からの時間 [s]")
    subtitle = "PyWavelets 精度12｜記録端を含む全時刻" if pywt12 else "水色の破線は端部影響域の境界（COI）"
    fig.suptitle(f"100秒の静止立位3試行｜COM速度（HP 0.02 Hz）\n{subtitle}", fontsize=15)
    fig.colorbar(image, ax=axes, shrink=0.85, extend="both", label="CWTパワー [(mm/s)²]（対数色尺度）")
    fig.savefig(output / "rest_cwt_and_grid.png", dpi=160)
    plt.close(fig)
    return low, high


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delta-t", type=float, default=5, help="Time bin width in seconds")
    parser.add_argument("--delta-f", type=float, default=0.02, help="Frequency bin width in Hz")
    parser.add_argument("--pywt12", action="store_true", help="Use the archived sweep CWT settings")
    args = parser.parse_args()
    time_edges = grid_edges(0, TIME_LIMIT, args.delta_t)
    frequency_edges = grid_edges(*FREQUENCY_LIMITS, args.delta_f)
    folders = sorted(RECORDINGS.glob("20261129_seguchi_100s_rest_*"))
    if [folder.name.rsplit("_", 1)[1] for folder in folders] != ["016", "017", "018"]:
        raise ValueError("Expected the 29 November trials 016, 017 and 018")
    output = PYWT12_OUTPUT if args.pywt12 else OUTPUT
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
    scales = (pywt.frequency2scale(WAVELET, TARGET_FREQUENCIES * DT, precision=8)
              if args.pywt12 else WAVELET.center_frequency / (TARGET_FREQUENCIES * DT))
    trials = [analyze(folder, scales, time_edges, frequency_edges, output, pywt12=args.pywt12)
              for folder in folders]
    low, high = plot(trials, time_edges, frequency_edges, args.delta_t, args.delta_f,
                     output, pywt12=args.pywt12)

    links = "".join(
        f'<li>試行 {trial}（{time.size} サンプル） '
        f'<a href="rest_{trial}_grid.csv">区画平均CSV</a> · '
        f'<a href="rest_{trial}_cwt.npz">複素CWT・パワー・区画平均NPZ</a></li>'
        for trial, time, *_ in trials
    )
    if args.pywt12:
        notes = """<p>複素Morlet cmor1.5-1.0、90 Hz、PyWaveletsのFFT法（精度12）。
配色はViridisです。記録端も区画平均と表示に含めています。</p>"""
        mask_note = ""
    else:
        notes = """<p>水色の破線はcmor1.5-1.0のCOI境界です。図の区画平均には端部の値も含めています。
CSVにはCOIで端部を除外した平均と有効点数も収録しました。</p>
<p>複素Morlet cmor1.5-1.0、90 Hz。カーネルを標本時刻で直接評価してFFTで線形畳み込みしました。</p>"""
        mask_note = "・COI有効マスク"
    (output / "index.html").write_text(f"""<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>100秒の静止立位3試行のCWT</title>
<style>body{{max-width:1320px;margin:2rem auto;padding:0 1rem;font:16px/1.65 Meiryo,sans-serif;color:#202b3b}}img{{width:100%;height:auto}}</style>
<h1>100秒の静止立位3試行のCWT</h1>
<p>2026年11月29日の試行016〜018。左列はCOM速度（HP 0.02 Hz）の複素CWTパワー |W|²、
右列は元の線形パワーを {args.delta_t:g} 秒 × {args.delta_f:g} Hz の各区画で算術平均した結果です。
各図の色尺度は共通で、全3試行の表示帯域における元パワーの1〜99.5パーセンタイル
（{low:.4g}〜{high:.4g}）を対数表示しています。</p>
<img src="rest_cwt_and_grid.png" alt="静止立位3試行のCWTパワーと時間周波数グリッドの区画平均">
{notes}
<p>表示と区画平均は0.02〜0.6 Hzです。NPZには0.02〜1.0 Hzの複素係数・パワー{mask_note}、
COM速度、区画境界と区画平均を収録しました。区画平均は倍精度で計算し、元の係数・パワーは単精度で保存しました。</p>
<ul>{links}</ul>
</html>
""", encoding="utf-8")


if __name__ == "__main__":
    main()
