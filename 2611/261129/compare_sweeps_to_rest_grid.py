"""Divide individual sweep CWT power points by the matching 100 s rest grid cells."""

import argparse
import json

import numpy as np
import pandas as pd

from plot_rest_wavelet import (
    DT, HERE, RECORDINGS, WAVELET, OUTPUT as REST, PYWT12_OUTPUT as REST_PYWT12,
    cell_indices, morlet_cwt, plt, patheffects,
)

SWEEPS = HERE.parent / "261128" / "wavelet_velocity_com_velocity_hp0p02"
OUTPUT = HERE / "wavelet_sweep_rest_grid_ratio"
PYWT12_OUTPUT = HERE / "wavelet_sweep_rest_grid_ratio_pywt12"
DB_LIMIT = 30
RATIO_LIMIT = 10


def read_rest_grid(rest_directory, output, trial_ids=("016", "017", "018")):
    means, counts = [], []
    for trial in trial_ids:
        with np.load(rest_directory / f"rest_{trial}_cwt.npz") as rest:
            t_edges = rest["time_edges_s"]
            f_edges = rest["frequency_edges_hz"]
            if means:
                np.testing.assert_array_equal(t_edges, time_edges)
                np.testing.assert_array_equal(f_edges, frequency_edges)
            time_edges, frequency_edges = t_edges, f_edges
            means.append(rest["cell_mean_power"])
            counts.append(rest["cell_count"])
    background = np.mean(means, axis=0)
    if np.any(background[np.isfinite(background)] <= 0):
        raise ValueError("Nonpositive rest background in occupied cells")
    fi, ti = np.indices(background.shape)
    data = {
        "time_start_s": time_edges[ti.ravel()], "time_end_s": time_edges[ti.ravel() + 1],
        "frequency_start_hz": frequency_edges[fi.ravel()], "frequency_end_hz": frequency_edges[fi.ravel() + 1],
        "background_power": background.ravel(),
    }
    for trial, mean, count in zip(trial_ids, means, counts, strict=True):
        data[f"rest_{trial}_mean_power"] = mean.ravel()
        data[f"rest_{trial}_sample_count"] = count.ravel()
    pd.DataFrame(data).to_csv(output / "rest_grid_background.csv", index=False, float_format="%.12g")
    return time_edges, frequency_edges, background


def ratio_to_db(ratio):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10 * np.log10(ratio)


def analyze(path, time_edges, frequency_edges, background, output, *, pywt12,
            recordings=RECORDINGS, label_prefix="20261128_seguchi_100s_sweep_"):
    stem = path.name.removesuffix("_com_cwt.npz")
    label = stem.removeprefix(label_prefix)
    with np.load(path) as archive:
        time, frequencies = archive["time_s"], archive["frequency_hz"]
        show = (frequencies >= frequency_edges[0]) & (frequencies <= frequency_edges[-1])
        frequencies = frequencies[show]
        stored_power = archive["power"][show]
    if time[0] < time_edges[0] or time[-1] > time_edges[-1]:
        raise ValueError(f"Sweep timestamps outside rest grid in {label}")
    ti = cell_indices(time, time_edges)
    fi = cell_indices(frequencies, frequency_edges)
    denominator = background[np.ix_(fi, ti)]
    stored_ratio = stored_power / denominator
    ratios = {"stored_power_ratio": stored_ratio}
    if not pywt12:
        filtered = pd.read_csv(SWEEPS / f"{stem}_filtered_com.csv")
        velocity = np.interp(time, filtered.stimulus_elapsed_s, filtered.com_velocity_mm_s)
        scales = WAVELET.center_frequency / (frequencies * DT)
        matched_power = np.abs(morlet_cwt(velocity, scales))**2
        ratios["matched_power_ratio"] = matched_power / denominator

    metadata = json.loads((recordings / stem / f"{stem}_metadata.json").read_text(encoding="utf-8-sig"))
    stimulus = metadata["stimulus"]
    if stimulus["waveform"] != "ap_velocity_log_band_sweep":
        raise ValueError(f"Unexpected stimulus in {label}")
    start, end = stimulus["analysis_interval_s"]
    first, last = stimulus["start_frequency_hz"], stimulus["end_frequency_hz"]
    track = first * (last / first)**np.clip((time - start) / (end - start), 0, 1)
    np.savez_compressed(
        output / f"{label}_ratio.npz", time_s=time, frequency_hz=frequencies,
        stimulus_frequency_hz=track, time_bin=ti, frequency_bin=fi,
        **{name: ratio.astype(np.float32) for name, ratio in ratios.items()},
    )
    nearest = np.abs(frequencies[:, None] - track).argmin(axis=0)
    along = (nearest, np.arange(time.size))
    core = (time >= start) & (time <= end)
    stored = stored_ratio[along][core]
    summary = {
        "trial": label, "band": stimulus["band"], "core_s": core.sum() * DT,
    }
    if pywt12:
        summary.update(median_ratio=np.median(stored),
                       above_one_pct=100 * np.mean(stored > 1),
                       at_least_twice_pct=100 * np.mean(stored >= 2))
    else:
        matched = ratio_to_db(ratios["matched_power_ratio"][along][core])
        summary.update(stored_cwt_median_db=np.median(ratio_to_db(stored)),
                       matched_cwt_median_db=np.median(matched),
                       matched_above_0db_pct=100 * np.mean(matched > 0),
                       matched_above_3db_pct=100 * np.mean(matched >= 3))
    if pywt12:
        print(f"{label}: median ratio {summary['median_ratio']:.3f}", flush=True)
        plotted = (stored_ratio.astype(np.float32),)
    else:
        print(f"{label}: stored {summary['stored_cwt_median_db']:+.2f} dB", flush=True)
        plotted = tuple(ratio_to_db(ratio).astype(np.float32) for ratio in ratios.values())
    return summary, (time, frequencies, track, start, end, plotted)


def plot(trials, index, title, path, *, linear_ratio=False, reversed_down=False,
         shape=(4, 3), figsize=(15.8, 11)):
    fig, axes = plt.subplots(*shape, figsize=figsize, sharex=True, sharey=True,
                             layout="constrained")
    cmap = plt.get_cmap("viridis").with_extremes(bad="#e4e6ec")
    low, high = (0, RATIO_LIMIT) if linear_ratio else (-DB_LIMIT, DB_LIMIT)
    for ax, (summary, (time, frequency, track, start, end, values)) in zip(axes.flat, trials, strict=True):
        frequency_step = frequency[1] - frequency[0]
        mesh = ax.imshow(values[index], cmap=cmap, origin="lower", aspect="auto", interpolation="nearest",
                         vmin=low, vmax=high,
                         extent=(time[0] - DT / 2, time[-1] + DT / 2,
                                 frequency[0] - frequency_step / 2, frequency[-1] + frequency_step / 2))
        line, = ax.plot(time, track, color="white", lw=0.95)
        line.set_path_effects([patheffects.withStroke(linewidth=2.1, foreground="#242a35")])
        for edge in (start, end):
            ax.axvline(edge, color="#555a65", ls=":", lw=0.8)
        ax.set(title=summary["trial"], xlim=(0, 100), ylim=(frequency[0], 0.6))
    fig.supxlabel("表示時刻 [s]（Up: t ／ Down: 100 − t）" if reversed_down else "試行開始からの時間 [s]")
    fig.supylabel("周波数 [Hz]")
    fig.suptitle(f"{title}\n白線は刺激の瞬時周波数｜記録端を含む全時刻", fontsize=15)
    unit = "倍" if linear_ratio else "dB"
    fig.colorbar(mesh, ax=axes, shrink=0.84, extend="max" if linear_ratio else "both",
                 ticks=np.arange(RATIO_LIMIT + 1) if linear_ratio else None,
                 label=f"静止立位の区画平均に対するパワー比 [{unit}]")
    fig.savefig(path, dpi=145)
    plt.close(fig)


def plot_reversed_down():
    paired = {(band, direction): [] for band in (1, 2, 3) for direction in ("up", "down")}
    paths = sorted(SWEEPS.glob("*_com_cwt.npz"), key=lambda p: int(p.name.split("_")[-3]))
    for path in paths:
        stem = path.name.removesuffix("_com_cwt.npz")
        label = stem.removeprefix("20261128_seguchi_100s_sweep_")
        metadata = json.loads((RECORDINGS / stem / f"{stem}_metadata.json").read_text(encoding="utf-8"))
        stimulus = metadata["stimulus"]
        start, end = stimulus["analysis_interval_s"]
        with np.load(PYWT12_OUTPUT / f"{label}_ratio.npz") as saved:
            time = saved["time_s"]
            frequencies = saved["frequency_hz"]
            track = saved["stimulus_frequency_hz"]
            ratio = saved["stored_power_ratio"]
        if stimulus["direction"] == "down":
            time = 100 - time[::-1]
            track = track[::-1]
            ratio = ratio[:, ::-1]
            start, end = 100 - end, 100 - start
            label += "（時間反転）"
        paired[stimulus["band"], stimulus["direction"]].append(
            ({"trial": label}, (time, frequencies, track, start, end, (ratio,))),
        )
    if any(len(items) != 2 for items in paired.values()):
        raise ValueError("Expected two up/down pairs in each of the three bands")
    ordered = [paired[band, direction][repeat]
               for repeat in range(2) for direction in ("up", "down") for band in (1, 2, 3)]
    plot(ordered, 0, "帯域別のUpとDown｜2・4行目のDownを時間反転",
         PYWT12_OUTPUT / "stored_cwt_ratio_linear_down_reversed.png",
         linear_ratio=True, reversed_down=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pywt12", action="store_true", help="Use the precision-12 rest grid")
    parser.add_argument("--reverse-down", action="store_true",
                        help="Plot the saved precision-12 ratios with the down trials reversed in time")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
    if args.reverse_down:
        plot_reversed_down()
        return
    output = PYWT12_OUTPUT if args.pywt12 else OUTPUT
    rest_directory = REST_PYWT12 if args.pywt12 else REST
    output.mkdir(exist_ok=True)
    grid = read_rest_grid(rest_directory, output)
    paths = sorted(SWEEPS.glob("*_com_cwt.npz"), key=lambda p: int(p.name.split("_")[-3]))
    if len(paths) != 12:
        raise ValueError(f"Expected 12 sweeps, found {len(paths)}")
    trials = [analyze(path, *grid, output, pywt12=args.pywt12) for path in paths]
    summary = pd.DataFrame([entry[0] for entry in trials])
    summary.to_csv(output / "sweep_summary.csv", index=False, float_format="%.9g")
    if args.pywt12:
        plot(trials, 0, "刺激12試行の背景比｜刺激・静止立位ともPyWavelets 精度12",
             output / "stored_cwt_ratio_linear.png", linear_ratio=True)
        figures = """<section><h2>刺激・静止立位ともPyWavelets 精度12</h2>
<p>刺激12試行には保存済みの各点のパワーを使用しました。分母は同じ計算法で再計算した静止立位の区画平均です。</p>
<img src="stored_cwt_ratio_linear.png" alt="同じ精度12で計算した刺激と静止のパワー比（線形表示）"></section>"""
        color_note = (f"色は線形のパワー比のViridis表示で、共通範囲は0〜{RATIO_LIMIT}倍です。"
                      f"{RATIO_LIMIT}倍を超える点は上限の色で表示します。1倍で静止の区画平均と等しくなります。")
        headers = "<th>パワー比の中央値 [倍]</th><th>2倍以上 [%]</th>"
        values = zip(summary.median_ratio, summary.at_least_twice_pct, strict=True)
        cells = [f"<td>{ratio:.2f}</td><td>{pct:.0f}</td>" for ratio, pct in values]
    else:
        plot(trials, 1, "同じCWT計算法で比較した刺激12試行の背景比", output / "matched_cwt_ratio_db.png")
        plot(trials, 0, "保存済みの刺激パワーをそのまま割った背景比", output / "stored_cwt_ratio_db.png")
        figures = """<section><h2>刺激側も静止立位と同じCWT計算法で再計算</h2>
<p>保存済みCOM速度から90 Hzの標本点でMorletカーネルを直接評価しました。</p>
<img src="matched_cwt_ratio_db.png" alt="計算法をそろえた12試行の背景比"></section>
<section><h2>元の保存パワーを使った場合</h2>
<p>刺激側はPyWaveletsの精度12、静止側はカーネルの直接評価です。低周波で生じる計算法の差も比に含まれます。</p>
<img loading="lazy" src="stored_cwt_ratio_db.png" alt="保存済みパワー12試行の背景比"></section>"""
        headers = ("<th>保存パワーの比の中央値 [dB]</th><th>計算法をそろえた比の中央値 [dB]</th>"
                   "<th>計算法をそろえた比が+3 dB以上 [%]</th>")
        color_note = (f"色は 10 log₁₀(比) のViridis表示で、共通範囲は±{DB_LIMIT} dBです。"
                      "0 dBは静止の区画平均と同じ、+3 dBは約2倍です。")
        cells = [
            f"<td>{row.stored_cwt_median_db:+.2f}</td><td>{row.matched_cwt_median_db:+.2f}</td>"
            f"<td>{row.matched_above_3db_pct:.0f}</td>" for row in summary.itertuples()
        ]
    rows = "".join(
        f'<tr><th scope="row">{trial}</th>{cell}<td><a href="{trial}_ratio.npz">NPZ</a></td></tr>'
        for trial, cell in zip(summary.trial, cells, strict=True)
    )
    (output / "index.html").write_text(f"""<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>刺激12試行と100秒静止立位のパワー比</title>
<style>body{{max-width:1320px;margin:2rem auto;padding:0 1rem;color:#202b3b;font:16px/1.65 Meiryo,sans-serif}}
img{{width:100%;height:auto}}section{{margin:2rem 0}}table{{border-collapse:collapse}}th,td{{padding:.35rem .8rem;border-bottom:1px solid #d8dde5;text-align:right}}</style>
<h1>刺激12試行と100秒静止立位のパワー比</h1>
<p>静止立位016〜018の線形CWTパワーを、同じ5秒×0.02 Hzの各区画で等重み平均しました。
刺激試行の各点を、その時刻と周波数を含む区画の静止平均で割りました。
分子の時間・周波数解像度は元のままです。{color_note}
刺激・静止立位ともCOIによる端部除外を行わず、記録端のパワーを含めています。</p>
{figures}
<section><h2>刺激の瞬時周波数に沿った集計</h2>
<p>10〜95秒のスイープ区間で、白線に最も近いCWT周波数の全時点を集計しました。</p>
<table><thead><tr><th>試行</th>{headers}<th>全点の比</th></tr></thead><tbody>{rows}</tbody></table>
<p><a href="sweep_summary.csv">集計CSV</a> · <a href="rest_grid_background.csv">静止立位の区画平均CSV</a>
· <a href="../{rest_directory.name}/index.html">元の静止立位の図</a></p>
<p>NPZの比は線形値で、行が周波数、列が時刻です。区画インデックスも含みます。
横方向や縦方向の区画境界で、分母が切り替わって色が段状に変わることがあります。
比はパワーの比較値で、刺激への同期や統計的有意性は評価していません。</p></section>
</html>
""", encoding="utf-8")


if __name__ == "__main__":
    main()
