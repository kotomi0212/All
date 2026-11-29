"""Compute quiet-standing–referenced CWT power ratios for the 29 November sweeps."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pywt

import compare_sweeps_to_rest_grid as ratio
import plot_rest_wavelet as rest


RECORDING_DIR = "research_sync/recordings/saved"
SWEEP_CONDITIONS = ("band2_up", "band3_up", "band2_down", "band3_down")
SOURCE_COMMITS = {
    "mura": "de6aeed3599ee2a3c020d663dde44e90c89224f6",
    "kishi": "66d19a72f1af7261ced508f707d12d88e2a42f1d",
    "onishi": "66d19a72f1af7261ced508f707d12d88e2a42f1d",
}


def find_sweeps(commit, sweep_prefix):
    files = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", commit, "--", RECORDING_DIR], text=True,
    )
    names = [Path(file).parent.name for file in files.splitlines()
             if Path(file).name.startswith(sweep_prefix) and file.endswith("_metadata.json")]
    ordered = []
    for condition in SWEEP_CONDITIONS:
        matches = [name for name in names if name.startswith(f"{sweep_prefix}{condition}_")]
        if len(matches) != 1:
            raise ValueError(f"Expected one {sweep_prefix}{condition} trial, got {matches}")
        ordered.extend(matches)
    return ordered


def extract_recording(ref, name, directory):
    folder = directory / name
    folder.mkdir()
    for suffix in ("metadata.json", "quest.csv", "combalance.csv"):
        filename = f"{name}_{suffix}"
        git_path = f"{RECORDING_DIR}/{name}/{filename}"
        contents = subprocess.check_output(["git", "show", f"{ref}:{git_path}"])
        (folder / filename).write_bytes(contents)
    return folder


def calculate_sweep(folder, scales, work_dir):
    name = folder.name
    metadata = json.loads((folder / f"{name}_metadata.json").read_text(encoding="utf-8-sig"))
    stimulus = metadata["stimulus"]
    if (metadata["termination"] != "complete"
            or stimulus["waveform"] != "ap_velocity_log_band_sweep"
            or stimulus["duration_s"] != rest.TIME_LIMIT
            or stimulus["analysis_interval_s"] != [10, 95]):
        raise ValueError(f"Expected a complete 100 s sweep: {name}")

    time, velocity = rest.load_filtered_com_velocity(folder, metadata)
    coefficients, frequency = pywt.cwt(
        velocity - velocity.mean(), scales, rest.WAVELET,
        sampling_period=rest.DT, method="fft", precision=12,
    )
    np.testing.assert_allclose(frequency, rest.TARGET_FREQUENCIES, rtol=1e-14)
    power = np.abs(coefficients)**2
    if not np.isfinite(power).all() or time[0] > 10 or time[-1] < 95:
        raise ValueError(f"Invalid power or incomplete sweep interval: {name}")
    path = work_dir / f"{name}_com_cwt.npz"
    np.savez(path, time_s=time, frequency_hz=rest.TARGET_FREQUENCIES, power=power)
    return path


def reverse_down(trials):
    for summary, panel in trials:
        if "_down_" not in summary["trial"]:
            yield summary, panel
            continue
        time, frequency, track, start, end, values = panel
        label = summary["trial"] + "（時間反転）"
        yield {**summary, "trial": label}, (
            rest.TIME_LIMIT - time[::-1], frequency, track[::-1],
            rest.TIME_LIMIT - end, rest.TIME_LIMIT - start, (values[0][:, ::-1],),
        )


def write_report(output, subject, summary, commit):
    rows = "".join(
        f'<tr><th scope="row">{row.trial}</th><td>{row.median_ratio:.2f}</td>'
        f'<td>{row.above_one_pct:.1f}</td><td>{row.at_least_twice_pct:.1f}</td>'
        f'<td><a href="{row.trial}_ratio.npz">NPZ</a></td></tr>'
        for row in summary.itertuples()
    )
    (output / "index.html").write_text(f"""<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{subject}さんの静止立位基準のCWTパワー比</title>
<style>
body{{max-width:1200px;margin:2rem auto;padding:0 1rem;color:#202b3b;font:16px/1.65 Meiryo,sans-serif}}
img{{width:100%;height:auto}}table{{border-collapse:collapse}}th,td{{padding:.35rem .8rem;border-bottom:1px solid #d8dde5;text-align:right}}
</style>
<h1>{subject}さんの静止立位基準のCWTパワー比</h1>
<p>2026年11月29日の本人の100秒静止立位001を基準にしました。
刺激時のCOM速度の各CWTパワーを、同じ時刻と周波数を含む静止立位の5秒×0.02 Hz区画の平均で割りました。
両条件とも0.02 Hzハイパス後のCOM変位から速度を求め、90 Hz、複素Morlet、PyWavelets精度12で処理しました。
記録端を含みます。</p>
<h2>刺激の瞬時周波数に沿った集計</h2>
<p>10〜95秒について、白線に最も近いCWT周波数の比を各時点で集計しました。</p>
<table><thead><tr><th>試行</th><th>中央値［倍］</th><th>1倍超［%］</th>
<th>2倍以上［%］</th><th>全点の比</th></tr></thead><tbody>{rows}</tbody></table>
<p><a href="sweep_summary.csv">集計CSV</a> · <a href="rest_grid_background.csv">静止立位001の区画平均CSV</a></p>
<h2>帯域別のUpとDown</h2>
<p>色は0〜10倍で共通です。10倍を超える値も集計とNPZには元の値で収録しています。
下段のDownは比を計算した後に時間反転し、上下で周波数の変化方向をそろえました。</p>
<img src="power_ratio_down_reversed.png" alt="帯域2・3のUpと時間反転したDownのパワー比">
<p><a href="power_ratio.png">全試行を実時間で表示した図</a></p>
<p>解析元の計測データのコミット <code>{commit}</code></p>
</html>
""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject", nargs="?", default="mura", choices=tuple(SOURCE_COMMITS))
    parser.add_argument("--ref", help="Git ref containing the recordings")
    args = parser.parse_args()
    ref = args.ref or SOURCE_COMMITS[args.subject]
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{ref}^{{commit}}"], text=True,
    ).strip()
    prefix = f"20261129_{args.subject}_100s_"
    sweep_prefix = prefix + "sweep_"
    sweep_names = find_sweeps(commit, sweep_prefix)
    output = rest.HERE / f"{args.subject}_wavelet_sweep_rest_grid_ratio_pywt12"
    output.mkdir(exist_ok=True)
    rest.plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
    scales = pywt.frequency2scale(rest.WAVELET, rest.TARGET_FREQUENCIES * rest.DT, precision=8)
    time_edges = rest.grid_edges(0, rest.TIME_LIMIT, 5)
    frequency_edges = rest.grid_edges(*rest.FREQUENCY_LIMITS, 0.02)

    with TemporaryDirectory(prefix=f"{args.subject}_wavelet_") as tmp:
        work_dir = Path(tmp)
        static = extract_recording(commit, prefix + "rest_001", work_dir)
        rest.analyze(static, scales, time_edges, frequency_edges, work_dir, pywt12=True)
        grid = ratio.read_rest_grid(work_dir, output, trial_ids=("001",))
        if not np.isfinite(grid[2]).all():
            raise ValueError("Static trial does not cover every time-frequency cell")
        trials = []
        for name in sweep_names:
            folder = extract_recording(commit, name, work_dir)
            path = calculate_sweep(folder, scales, work_dir)
            trials.append(ratio.analyze(
                path, *grid, output, pywt12=True, recordings=work_dir, label_prefix=sweep_prefix,
            ))

    summary = pd.DataFrame([entry[0] for entry in trials])
    summary.to_csv(output / "sweep_summary.csv", index=False, float_format="%.9g")
    figure_options = dict(linear_ratio=True, shape=(2, 2), figsize=(12, 7))
    title = f"{args.subject}さんの静止立位基準のCWTパワー比｜COM速度・刺激4試行"
    ratio.plot(trials, 0, title, output / "power_ratio.png", **figure_options)
    ratio.plot(list(reverse_down(trials)), 0, title, output / "power_ratio_down_reversed.png",
               reversed_down=True, **figure_options)
    write_report(output, args.subject, summary, commit)


if __name__ == "__main__":
    main()
