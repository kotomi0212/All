"""Compare sweep COM-velocity CWT power with the three quiet-standing trials."""

import json

import matplotlib
import numpy as np
import pandas as pd
import pywt
from scipy.signal import fftconvolve

matplotlib.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt

from export_velocity_wavelet_phase import (
    COM_POWER, DT, INPUT_POWER, RECORDINGS, ROOT, WAVELET, checked_cwt,
)

REST_POWER = ROOT / "wavelet_rest_com_velocity_hp0p02"
OUTPUT = ROOT / "wavelet_rest_background"
BANDWIDTH = pywt.ContinuousWavelet(WAVELET).bandwidth_frequency
REFERENCE_HZ = 0.05
DB_LIMIT = 30
PLOT_STRIDE = 9
SCALE_WINDOW_OCTAVES = 0.6


def edge_distance(time):
    return np.minimum(time - time[0], time[-1] - time)


def read_background(paths, frequencies, margin):
    table = {"frequency_hz": frequencies, "coi_margin_s": margin}
    profiles = []
    checks = []
    nearest = np.argmin(abs(frequencies - REFERENCE_HZ))
    for path in paths:
        trial = path.name.removesuffix("_cwt.npz").rsplit("_", 1)[1]
        with np.load(path) as data:
            np.testing.assert_array_equal(frequencies, data["frequency_hz"])
            time = data["time_s"]
            power = data["power"]
        if not np.isfinite(power).all() or np.any(power < 0):
            raise ValueError(f"Invalid rest power in {path.name}")
        distance = edge_distance(time)
        valid = distance[None, :] >= margin[:, None]
        counts = valid.sum(axis=1)
        profile = np.divide(np.sum(power, axis=1, where=valid), counts,
                            out=np.full(frequencies.shape, np.nan), where=counts > 0)
        table[f"rest_{trial}_mean_power"] = profile
        table[f"rest_{trial}_valid_samples"] = counts
        table[f"rest_{trial}_valid_seconds"] = counts * DT
        profiles.append(profile)
        exact_margin = np.sqrt(BANDWIDTH) / REFERENCE_HZ  # cmor center frequency = 1
        usable = time[distance >= exact_margin]
        checks.append({
            "trial": trial, "samples_at_0p05_hz": len(usable),
            "seconds_at_0p05_hz": len(usable) * DT,
            "start_at_0p05_hz": float(usable[0]) if usable.size else None,
            "end_at_0p05_hz": float(usable[-1]) if usable.size else None,
            "seconds_at_nearest_grid_frequency": counts[nearest] * DT,
        })
    # A usable reference requires data from all three trials.
    background = np.mean(profiles, axis=0)
    table["background_power"] = background
    return pd.DataFrame(table), checks


def scale_weights(scales):
    """Integrate a box window over cells on the nonuniform log-scale grid."""
    centers = np.log2(scales)
    edges = np.r_[centers[0] + (centers[0] - centers[1]) / 2,
                  (centers[:-1] + centers[1:]) / 2,
                  centers[-1] + (centers[-1] - centers[-2]) / 2]
    half_width = SCALE_WINDOW_OCTAVES / 2
    return np.maximum(
        0, np.minimum(centers[:, None] + half_width, edges[:-1])
        - np.maximum(centers[:, None] - half_width, edges[1:]),
    )


def coherence_and_phase(com, stimulus, scales, valid, weights):
    """Compute scale-weighted coherence and the phase of the smoothed cross spectrum."""
    cross = com * stimulus.conj()
    spectra = np.stack([cross.real, cross.imag, abs(com)**2, abs(stimulus)**2])
    scale = scales[:, None]
    spectra = np.concatenate([spectra / scale, valid[None, :, :]])
    spectra *= valid
    for row, scale_samples in enumerate(scales):
        sigma = np.sqrt(BANDWIDTH / 2) * scale_samples
        offsets = np.arange(-int(np.ceil(4 * sigma)), int(np.ceil(4 * sigma)) + 1)
        kernel = np.exp(-0.5 * (offsets / sigma)**2)
        kernel /= kernel.sum()
        spectra[:, row] = fftconvolve(spectra[:, row], kernel[None, :],
                                       mode="same", axes=-1)
    real, imag, com_power, stim_power, support = weights @ spectra
    # Common support normalization cancels from both coherence and phase.
    usable = valid & (support > 0) & (com_power > 0) & (stim_power > 0)
    cross_power = real**2 + imag**2
    coherence = np.divide(cross_power, com_power * stim_power,
                          out=np.full(valid.shape, np.nan), where=usable)
    phase = np.where(usable & (cross_power > 0), np.degrees(np.arctan2(imag, real)), np.nan)
    return np.clip(coherence, 0, 1), phase


def analyze_trial(path, frequencies, background, margin, scales, weights):
    stem = path.name.removesuffix("_com_cwt.npz")
    label = stem.removeprefix("20261128_seguchi_100s_sweep_")
    directory = RECORDINGS / stem
    metadata = json.loads((directory / f"{stem}_metadata.json").read_text(encoding="utf-8"))
    sweep = metadata["stimulus"]
    if sweep["waveform"] != "ap_velocity_log_band_sweep":
        raise ValueError(f"Unexpected stimulus in {stem}")
    start, end = sweep["analysis_interval_s"]
    first, last = sweep["start_frequency_hz"], sweep["end_frequency_hz"]

    quest = pd.read_csv(directory / f"{stem}_quest.csv")
    filtered = pd.read_csv(COM_POWER / f"{stem}_filtered_com.csv")
    with np.load(INPUT_POWER / f"{stem}_cwt.npz") as stimulus_ref, np.load(path) as com_ref:
        input_time, time = stimulus_ref["time_s"], com_ref["time_s"]
        np.testing.assert_array_equal(frequencies, com_ref["frequency_hz"])
        np.testing.assert_array_equal(frequencies, stimulus_ref["frequency_hz"])
        stimulus = np.interp(input_time, quest.stimulus_elapsed_s, quest.ap_velocity_m_s) * 1000
        com = np.interp(time, filtered.stimulus_elapsed_s, filtered.com_velocity_mm_s)
        stimulus_cwt, _ = checked_cwt(stimulus, input_time, np.linspace(0.02, 1, 240), stimulus_ref)
        com_cwt, _ = checked_cwt(com, time, frequencies, com_ref)
        power = com_ref["power"]

    com_valid = edge_distance(time)[None, :] >= margin[:, None]
    baseline = background[:, None]
    comparable = com_valid & np.isfinite(baseline)
    difference = np.where(comparable, power - baseline, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        db = np.where(comparable & (baseline > 0) & (power > 0),
                      10 * (np.log10(power) - np.log10(baseline)), np.nan)

    common_time, input_idx, com_idx = np.intersect1d(input_time, time, return_indices=True)
    input_valid = edge_distance(input_time)[None, input_idx] >= margin[:, None]
    coherence, phase = coherence_and_phase(
        com_cwt[:, com_idx], stimulus_cwt[:, input_idx], scales,
        com_valid[:, com_idx] & input_valid, weights,
    )
    # Fixed carrier frequency in the onset/offset, exponential in between.
    fraction = np.clip((time - start) / (end - start), 0, 1)
    instantaneous = first * (last / first)**fraction
    arrays = {"power_db": db, "power_difference": difference,
              "coherence_squared": coherence, "phase_com_minus_stimulus_deg": phase}
    np.savez_compressed(
        OUTPUT / f"{label}.npz", frequency_hz=frequencies, time_s=time,
        coherence_time_s=common_time, stimulus_frequency_hz=instantaneous,
        **{name: array.astype(np.float32) for name, array in arrays.items()},
    )

    closest = np.abs(frequencies[:, None] - instantaneous).argmin(axis=0)
    ridge = pd.DataFrame({
        "time_s": time, "stimulus_frequency_hz": instantaneous,
        "nearest_cwt_frequency_hz": frequencies[closest],
        "sweep_core": (time >= start) & (time <= end),
        "power_db": db[closest, np.arange(time.size)],
        "power_difference": difference[closest, np.arange(time.size)],
    })
    common_columns = np.arange(common_time.size)
    ridge.loc[com_idx, "coherence_squared"] = coherence[closest[com_idx], common_columns]
    ridge.loc[com_idx, "phase_com_minus_stimulus_deg"] = phase[closest[com_idx], common_columns]
    ridge.to_csv(OUTPUT / f"{label}_along_sweep.csv", index=False, float_format="%.9g")
    core = ridge.loc[ridge.sweep_core].dropna(subset=["power_db"])
    above = core.loc[core.power_db > 0].dropna(subset=["coherence_squared"])
    phase_values = above.phase_com_minus_stimulus_deg.dropna().to_numpy()
    phase_mean = np.exp(1j * np.deg2rad(phase_values)).mean() if phase_values.size else np.nan
    summary = {
        "trial": label,
        "valid_core_s": len(core) * DT,
        "db_median": core.power_db.median(),
        "above_background_pct": 100 * (core.power_db > 0).mean(),
        "above_3db_pct": 100 * (core.power_db >= 3).mean(),
        "coherence_median_when_above_background": above.coherence_squared.median(),
        "phase_circular_mean_deg_when_above_background": np.angle(complex(phase_mean), deg=True),
        "phase_resultant_length_when_above_background": abs(phase_mean),
    }
    display = frequencies <= 0.6
    plots = {name: array[display, ::PLOT_STRIDE].copy() for name, array in arrays.items()}
    plot_times = [t[::PLOT_STRIDE] for t in (time, common_time)]
    print(f"{label}: archived input/COM power verified", flush=True)
    return summary, plots, plot_times, (time, instantaneous, start, end)


def plot_background(table, rest_paths):
    fig, (power_ax, time_ax) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                              layout="constrained")
    frequency = table.frequency_hz
    for path in rest_paths:
        trial = path.name.removesuffix("_cwt.npz").rsplit("_", 1)[1]
        power_ax.plot(frequency, table[f"rest_{trial}_mean_power"], lw=1, label=trial)
        time_ax.plot(frequency, table[f"rest_{trial}_valid_seconds"], lw=1, label=trial)
    power_ax.plot(frequency, table.background_power, lw=2.2, color="#242a35", label="等重み平均 B(f)")
    power_ax.set(yscale="log", ylabel="静止立位のCWTパワー")
    time_ax.set(xlabel="周波数 [Hz]", ylabel="COI除外後の時間 [s]", xlim=(0.02, 1))
    for ax in (power_ax, time_ax):
        ax.axvline(REFERENCE_HZ, color="0.4", ls=":", lw=1)
        ax.grid(alpha=0.2)
    power_ax.legend()
    fig.suptitle("静止立位3試行の背景パワー｜COM速度（HP 0.02 Hz）")
    fig.savefig(OUTPUT / "rest_background.png", dpi=145)
    plt.close(fig)


def plot_overviews(trials, frequencies):
    difference_values = np.concatenate([trial[1]["power_difference"].ravel() for trial in trials])
    difference_limit = np.nanpercentile(np.abs(difference_values), 98)
    specs = [
        ("power_db", "静止立位に対するパワー比", "背景比 [dB]", "RdBu_r",
         -DB_LIMIT, DB_LIMIT, "both", [-30, -20, -10, -3, 0, 3, 10, 20, 30]),
        ("power_difference", "静止立位からのパワー増減", "CWTパワー差", "RdBu_r",
         -difference_limit, difference_limit, "both", None),
        ("coherence_squared", "刺激速度とCOM速度のウェーブレットコヒーレンス",
         "二乗コヒーレンス", "viridis", 0, 1, "neither", None),
        ("phase_com_minus_stimulus_deg", "平滑化した位相差（COM速度 − 刺激速度）",
         "位相差 [°]", "twilight_shifted", -180, 180, "neither", [-180, -90, 0, 90, 180]),
    ]
    for index, (key, title, color_label, palette, low, high, extend, ticks) in enumerate(specs):
        fig, axes = plt.subplots(4, 3, figsize=(15.8, 11), sharex=True, sharey=True,
                                 layout="constrained")
        cmap = plt.get_cmap(palette).with_extremes(bad="#e4e6ec")
        for ax, (summary, plots, times, track) in zip(axes.flat, trials, strict=True):
            time, instantaneous, start, end = track
            mesh = ax.pcolormesh(times[index // 2], frequencies, plots[key], cmap=cmap,
                                 vmin=low, vmax=high, shading="auto", rasterized=True)
            line, = ax.plot(time[::PLOT_STRIDE], instantaneous[::PLOT_STRIDE], color="white", lw=1)
            line.set_path_effects([path_effects.withStroke(linewidth=2.4, foreground="#232835")])
            for bound in (start, end):
                ax.axvline(bound, color="#515765", ls=":", lw=0.9)
            ax.set(title=summary["trial"], xlim=(0, 100), ylim=(0.02, 0.6))
        fig.supxlabel("刺激開始からの時間 [s]")
        fig.supylabel("周波数 [Hz]")
        fig.suptitle(f"{title}｜COM速度（HP 0.02 Hz）\n白線は刺激の瞬時周波数", fontsize=15)
        fig.colorbar(mesh, ax=axes, label=color_label, ticks=ticks, extend=extend, shrink=0.84)
        fig.savefig(OUTPUT / f"all_12_{key}.png", dpi=145)
        plt.close(fig)
    return float(difference_limit)


def write_report(table, checks, summaries, difference_limit):
    nearest = table.iloc[np.argmin(abs(table.frequency_hz - REFERENCE_HZ))].frequency_hz
    minimum = table.loc[table.background_power.notna(), "frequency_hz"].min()
    duration = min(item["seconds_at_0p05_hz"] for item in checks)
    nearest_duration = min(item["seconds_at_nearest_grid_frequency"] for item in checks)
    rows = "".join(
        f'<tr><th scope="row">{row["trial"]}</th>'
        f'<td>{row["valid_core_s"]:.1f}</td><td>{row["db_median"]:+.1f}</td>'
        f'<td>{row["above_background_pct"]:.0f}</td><td>{row["above_3db_pct"]:.0f}</td>'
        f'<td>{row["coherence_median_when_above_background"]:.2f}</td>'
        f'<td><a href="{row["trial"]}_along_sweep.csv">CSV</a> · '
        f'<a href="{row["trial"]}.npz">NPZ</a></td></tr>'
        for row in summaries
    )
    (OUTPUT / "index.html").write_text(
        f"""<!doctype html>
<html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>静止立位を基準にしたCOM速度のCWT解析</title>
<style>
body{{max-width:1320px;margin:2rem auto;padding:0 1rem;font:16px/1.65 Meiryo,sans-serif;color:#202b3b}}
section{{margin:2.8rem 0}} img{{width:100%;height:auto}}
table{{border-collapse:collapse;width:100%}} th,td{{border-bottom:1px solid #d8dde5;padding:.45rem;text-align:right}}
th:first-child{{text-align:left}} a{{color:#185880}} .scroll{{overflow-x:auto}}
</style>
<h1>静止立位を基準にしたCOM速度のCWT解析</h1>
<p>2026年11月28日の静止立位3試行（007、008、015）と刺激12試行を比較しました。
COMは変位に0.02 Hzのハイパスを適用してから微分した速度です。</p>
<section><h2>背景比と刺激の瞬時周波数</h2>
<p>色は 10 log₁₀(P/B) です。0 dBは背景と等しく、±3 dBは約2倍・約半分です。
全試行で ±{DB_LIMIT} dB の共通スケールを使い、範囲外は端の色で表示します。
白線は試行メタデータから計算した刺激の瞬時周波数です。点線で挟んだ10〜95秒が対数スイープ区間で、
その前後は周波数が一定の振幅ランプです。灰色はCOIの端部影響域、または背景を算出できない領域です。</p>
<img src="all_12_power_db.png" alt="12試行の背景比dBと刺激の瞬時周波数"></section>
<section><h2>静止立位の背景パワー</h2>
<p>未正規化のパワー |W|² を使用しました。cmor1.5-1.0 のガウス包絡のパワーが e⁻² に下がる
距離 √1.5/f 秒をCOIの目安とし、各端から除外しました。静止立位の各試行で周波数別に平均し、
3試行を等重みで平均しました。最低有効グリッド周波数は {minimum:.4f} Hz です。
0.0500 Hzで残る時間は各試行約 {duration:.2f} 秒です。最寄りのCWTグリッド {nearest:.4f} Hzでは
約 {nearest_duration:.2f} 秒で背景を推定しています。低周波の基準は限られた時間に基づきます。</p>
<p><a href="rest_background.csv">周波数別の背景パワー・有効サンプル数 CSV</a> ·
<a href="method.json">計算条件 JSON</a> ·
<a href="https://psl.noaa.gov/people/gilbert.p.compo/Torrence_compo1998.pdf">Torrence &amp; Compo (1998)</a> ·
<a href="https://pywavelets.readthedocs.io/en/latest/ref/cwt.html">PyWavelets のcmor定義</a></p>
<img src="rest_background.png" alt="静止立位3試行の周波数別パワーとCOI除外後の時間"></section>
<section><h2>白線に沿った比較</h2>
<p>10〜95秒のスイープ区間で、瞬時周波数に最も近いCWTグリッドの有効値を集計しました。
コヒーレンスの中央値は背景比が正で、入力・COMともCOIの有効域にある時点の集計です。</p>
<div class="scroll"><table><thead><tr><th>試行</th><th>有効時間 [s]</th>
<th>背景比中央値 [dB]</th><th>&gt; 0 dB [%]</th><th>≥ +3 dB [%]</th>
<th>正の背景比での二乗コヒーレンス中央値</th><th>データ</th></tr></thead>
<tbody>{rows}</tbody></table></div>
<p><a href="sweep_summary.csv">全12試行の集計 CSV（円平均位相と平均合成ベクトル長を含む）</a></p></section>
<section><h2>コヒーレンスと位相差</h2>
<p>刺激速度とCOM速度の複素CWTを再計算し、保存済みパワーと照合しました。二乗コヒーレンスは
スケール補正した交差スペクトルと各パワーを時間・スケール方向に平滑化して計算しています。
位相差は平滑化した W<sub>COM</sub> W<sub>刺激</sub><sup>*</sup> の偏角です。
負はCOMの遅れを表します。コヒーレンスと位相差は記述値で、有意性は検定していません。
位相差はコヒーレンス図とあわせて確認してください。</p>
<p><a href="https://npg.copernicus.org/articles/11/561/2004/">Grinsted et al. (2004)</a></p>
<img loading="lazy" src="all_12_coherence_squared.png" alt="12試行の二乗コヒーレンス">
<img loading="lazy" src="all_12_phase_com_minus_stimulus_deg.png" alt="12試行の平滑化位相差"></section>
<section><h2>線形パワー差</h2>
<p>各時刻・周波数で P − B を計算し、負値も保存しました。赤は背景からの増加、青は減少です。
図の色範囲は全試行の表示点における絶対値の98パーセンタイル（±{difference_limit:.4g}）です。
刺激時のパワーには、刺激に伴う揺れと自発的な揺れの干渉も含まれます。</p>
<img loading="lazy" src="all_12_power_difference.png" alt="12試行の線形パワー差"></section>
</html>""", encoding="utf-8",
    )
    (OUTPUT / "method.json").write_text(json.dumps({
        "rest_trials": checks, "wavelet": WAVELET, "sampling_hz": 90, "cwt_precision": 12,
        "coi": "distance from first/last observed sample >= sqrt(1.5)*scale_seconds (cmor power envelope e^-2)",
        "rest_aggregation": "Mean linear power within valid times per trial, then equally weight all three trials",
        "db_limits": [-DB_LIMIT, DB_LIMIT], "difference_limits": [-difference_limit, difference_limit],
        "coherence": "Squared coherence from spectra divided by scale; Gaussian smoothing in time "
                     "with sigma sqrt(1.5/2)*scale and 4-sigma truncation; full-width 0.6 octave box "
                     "with log-scale cell overlap weights; smoothing uses only points valid for both signals",
        "phase": "Argument in degrees of the smoothed COM * conjugate(stimulus) cross spectrum",
        "stimulus_curve": "Trial metadata start/end carrier frequency and core time interval; "
                          "exponential in core and held constant during onset and offset",
        "npz": "Row = frequency, column = time_s for dB/difference or coherence_time_s for "
               "coherence/phase; NaN for invalid cells; plots subsample every ninth time point",
    }, indent=2) + "\n", encoding="utf-8")


def main():
    rest = sorted(REST_POWER.glob("*_cwt.npz"))
    sweeps = sorted(COM_POWER.glob("*_com_cwt.npz"), key=lambda path: int(path.name.split("_")[-3]))
    if len(rest) != 3 or len(sweeps) != 12:
        raise ValueError(f"Expected 3 rest and 12 sweep trials, found {len(rest)} and {len(sweeps)}")
    OUTPUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
    with np.load(sweeps[0]) as first_sweep:
        frequencies = first_sweep["frequency_hz"]
    scales = pywt.frequency2scale(WAVELET, frequencies * DT, precision=8)
    margin = np.sqrt(BANDWIDTH) * scales * DT
    background, checks = read_background(rest, frequencies, margin)
    background.to_csv(OUTPUT / "rest_background.csv", index=False, float_format="%.10g")
    plot_background(background, rest)
    weights = scale_weights(scales)
    trials = [analyze_trial(path, frequencies, background.background_power.to_numpy(), margin,
                            scales, weights) for path in sweeps]
    summaries = [trial[0] for trial in trials]
    pd.DataFrame(summaries).to_csv(OUTPUT / "sweep_summary.csv", index=False, float_format="%.8g")
    difference_limit = plot_overviews(trials, frequencies[frequencies <= 0.6])
    write_report(background, checks, summaries, difference_limit)


if __name__ == "__main__":
    main()
