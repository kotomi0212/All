"""1周期窓FRF(target_comと同じ処理)の位相・ゲインを被験者ごとに箱ひげ図で示す(frf_boxplot.pyの1周期窓版)。

analyze.py の読み込みと周期ごとの係数計算をそのまま使い、窓だけを1周期にする(15周期→各被験者15点)。
被験者1=mura, 2=kai, 3=otsubo。1周期窓どうしは重ならないが、周期間の変動は応答の変化と推定のばらつきを分けていない。
箱は周期間のばらつきの記述であり信頼区間ではない。ゲインの縦軸は両周波数で共通。題目なし。
使い方: frf_boxplot_1cycle.py [--first-red]   (--first-red は第1周期を赤にした別図。4枚のSVG/PNGと frf_windows_1cycle.csv を出力。--check で3周期窓が既存CSVと一致するか検証)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze import SOURCE, estimate_windows, load_waveforms, plt, stimulus_time  # noqa: E402

ORDER = {"mura": "被験者1", "kai": "被験者2", "otsubo": "被験者3"}
TRIALS = {("mura", 0.2): range(1, 6), ("mura", 0.4): range(6, 11),
          ("kai", 0.2): range(1, 6), ("kai", 0.4): range(6, 11),
          ("otsubo", 0.2): range(10, 15), ("otsubo", 0.4): range(11, 16)}


def estimate(window_seconds=None):
    groups = []
    for (subject, frequency), trials in TRIALS.items():
        time = stimulus_time(frequency)
        waveforms = load_waveforms(SOURCE, subject, frequency, time, trials, True)
        if not np.isfinite(waveforms).all():
            raise ValueError(f"Nonfinite waveform: {subject}, {frequency} Hz")
        extra = {} if window_seconds is None else dict(window_seconds=window_seconds(frequency))
        groups.append(estimate_windows(time, waveforms, subject, frequency, **extra))
    return pd.concat(groups, ignore_index=True)


def check():
    """3周期窓が既存のtarget_com/frf_windows.csv(mura・kai)と一致するか。"""
    mine = estimate()
    old = pd.read_csv(HERE / "target_com" / "frf_windows.csv")
    keys = ["subject", "frequency_hz", "first_cycle"]
    merged = old.merge(mine, on=keys, suffixes=("_old", "_new"))
    for col in ("gain_ms", "phase_deg", "coherence"):
        print(col, "最大差", float(abs(merged[f"{col}_old"] - merged[f"{col}_new"]).max()), "行数", len(merged))


def plot(data, metric, frequency, gain_max, name, first_red=False, second_yellow=False):
    color = "#176a78"
    fig, ax = plt.subplots(figsize=(4.6, 4.2), layout="constrained")
    column = "gain_ms" if metric == "gain" else "phase_deg"
    sub = data[data.frequency_hz == frequency]
    values = [sub[sub.subject == s][column].to_numpy() for s in ORDER]
    if metric == "phase":
        ax.axhline(0, color="#8491a0", linewidth=.8, zorder=1)
    ax.boxplot(values, widths=.5, showmeans=False, patch_artist=True, zorder=2,
               boxprops=dict(facecolor="#d6e8eb", edgecolor=color), medianprops=dict(color=color, linewidth=1.8),
               whiskerprops=dict(color=color), capprops=dict(color=color),
               flierprops=dict(marker="o", markerfacecolor=color, markeredgecolor=color, markersize=4))
    rng = np.random.default_rng(0)
    for i, (v, s_) in enumerate(zip(values, ORDER), 1):
        jitter = rng.uniform(-.12, .12, len(v))
        ax.plot(i + jitter, v, "o", color=color, markersize=3.5, alpha=.55, zorder=3)
        if first_red:
            # 第1周期(1周期窓の最初)だけ赤。箱とひげは全15周期のまま。
            first = sub[sub.subject == s_].first_cycle.to_numpy() == 1
            ax.plot((i + jitter)[first], v[first], "o", color="#d62728", markersize=6.5, zorder=4)
        if second_yellow:
            # 第2周期だけ黄(縁取り付き)。
            second = sub[sub.subject == s_].first_cycle.to_numpy() == 2
            ax.plot((i + jitter)[second], v[second], "o", color="#f2c200", markeredgecolor="#8a6d00",
                    markeredgewidth=.8, markersize=6.5, zorder=4)
    if metric == "phase":
        ax.set(ylabel="位相 [°]", ylim=(-190, 190), yticks=[-180, -90, 0, 90, 180])
    else:
        ax.set(ylabel="ゲイン [ms]", ylim=(0, gain_max))
    ax.set_xticks(range(1, 4), list(ORDER.values()))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce3eb", linewidth=.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9eacb9")
    for ext in ("svg", "png"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=160)
    plt.close(fig)


def main():
    if "--check" in sys.argv:
        check()
        return
    if "--first-red-second-yellow" in sys.argv:  # 第1周期を赤、第2周期を黄にした別図
        data = pd.read_csv(HERE / "frf_windows_1cycle.csv", encoding="utf-8-sig")
        gain_max = 1.08 * data.gain_ms.max()
        for frequency in (0.2, 0.4):
            for metric in ("gain", "phase"):
                plot(data, metric, frequency, gain_max, f"{metric}_boxplot_{frequency:.1f}hz_1cycle_first_red_second_yellow", True, True)
        return
    if "--first-red" in sys.argv:  # 保存済みのfrf_windows_1cycle.csvから、第1周期を赤にした別図を作る
        data = pd.read_csv(HERE / "frf_windows_1cycle.csv", encoding="utf-8-sig")
        gain_max = 1.08 * data.gain_ms.max()
        for frequency in (0.2, 0.4):
            for metric in ("gain", "phase"):
                plot(data, metric, frequency, gain_max, f"{metric}_boxplot_{frequency:.1f}hz_1cycle_first_red", True)
        return
    data = estimate(window_seconds=lambda f: 1 / f)
    data = data.drop(columns="coherence")  # 1周期窓の窓内コヒーレンスは常に1
    data.to_csv(HERE / "frf_windows_1cycle.csv", index=False, float_format="%.9g", encoding="utf-8-sig")
    gain_max = 1.08 * data.gain_ms.max()
    for frequency in (0.2, 0.4):
        for metric in ("gain", "phase"):
            plot(data, metric, frequency, gain_max, f"{metric}_boxplot_{frequency:.1f}hz_1cycle")
    print(data.groupby(["frequency_hz", "subject"])[["gain_ms", "phase_deg"]].describe().round(1).to_string())


if __name__ == "__main__":
    main()
