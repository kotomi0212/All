"""mura・kai・otsuboの0.4 Hz単一正弦波(15周期。mura・kaiは試行6〜10、otsuboは11〜15)を1周期窓で解析する(題目なしSVG)。

otsubo 0.2→0.4 Hzスイープの0.4 Hz区間と同じ処理: 5試行の波形を平均し(出力は2 Hzローパスした目標重心変位、
入力は刺激速度)、周期ごとに調和係数を求めてゲイン・位相を出す。1周期窓では窓内の周期間コヒーレンスが
常に1になるため、コヒーレンスは同じ周期の試行間(5試行)で |ΣYU*|²/(Σ|U|²Σ|Y|²) を計算する。
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1220_otsubo_sweep"))
from overlay import RATE, SOURCE, load_trial, plt, source_file  # noqa: E402
from phase_windows import cycle_coefficients  # noqa: E402

FREQUENCY = 0.4
CONDITION = "study_pilot_ap_single_sine_20cm_s_0.4hz_15cycles"
SUBJECT_TRIALS = {"mura": range(6, 11), "kai": range(6, 11), "otsubo": range(11, 16)}


def analyze(source, subject, trials, output):
    first = source / f"20261220_{subject}_{CONDITION.removeprefix('study_')}_{trials[0]:03}"
    stimulus = json.loads(source_file(first, "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]
    block, = stimulus["frequency_blocks"]
    time = np.arange(round(stimulus["duration_s"] * RATE) + 1) / RATE
    loaded = [load_trial(source, trial, time, subject=subject, condition=CONDITION) for trial in trials]
    velocities = np.array([v for v, *_ in loaded])
    targets = np.array([t for _, t, *_ in loaded])
    if not np.isfinite(velocities).all() or not np.isfinite(targets).all():
        raise ValueError(f"Nonfinite waveform: {subject}")

    mean = cycle_coefficients(time, velocities.mean(0), targets.mean(0), block)
    trial = np.array([cycle_coefficients(time, v, t, block) for v, t in zip(velocities, targets)])
    u, y = trial[..., 0], trial[..., 1]
    coherence = abs((y * u.conj()).mean(0)) ** 2 / ((abs(u) ** 2).mean(0) * (abs(y) ** 2).mean(0))
    response = mean[:, 1] * mean[:, 0].conj() / abs(mean[:, 0]) ** 2
    cycle = np.arange(1, len(response) + 1)
    table = pd.DataFrame(dict(cycle=cycle, start_s=(cycle - 1) / FREQUENCY, end_s=cycle / FREQUENCY,
                              gain_ms=1000 * abs(response), phase_deg=np.angle(response, deg=True),
                              coherence_across_trials=coherence))
    table.to_csv(output / f"{subject}_0.4hz_1cycle.csv", index=False, float_format="%.9g", encoding="utf-8-sig")
    print(subject, "trials", list(trials))
    print(table.round(3).to_string(index=False))

    color = "#176a78"
    fig, (gain, phase, coh) = plt.subplots(3, 1, sharex=True, figsize=(5.6, 6.2), layout="constrained")
    gain.plot(cycle, table.gain_ms, "o-", color=color, linewidth=1.6, markersize=5)
    gain.set(ylabel="ゲイン [ms]", ylim=(0, None))
    phase.axhline(0, color="#8491a0", linewidth=.8, zorder=1)
    phase.plot(cycle, table.phase_deg, "o-", color=color, linewidth=1.2, markersize=5)
    phase.set(ylabel="位相 [°]", ylim=(-190, 190), yticks=[-180, -90, 0, 90, 180])
    coh.plot(cycle, table.coherence_across_trials, "o-", color=color, linewidth=1.6, markersize=5)
    coh.set(ylabel="試行間コヒーレンス γ²", ylim=(-.025, 1.025), yticks=np.linspace(0, 1, 5),
            xlabel="刺激開始からの周期番号(1周期窓、0.4 Hz)", xticks=cycle, xlim=(.5, len(cycle) + .5))
    for ax in (gain, phase, coh):
        ax.set_axisbelow(True)
        ax.grid(color="#dce3eb", linewidth=.65)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / f"{subject}_0.4hz_1cycle.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    for subject, trials in SUBJECT_TRIALS.items():
        analyze(args.source, subject, trials, args.output)


if __name__ == "__main__":
    main()
