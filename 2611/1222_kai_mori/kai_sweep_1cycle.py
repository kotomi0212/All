"""kai 12/22 0.2→0.4 Hz上昇スイープ(試行6〜10)の各周波数区間(5周期)を1周期窓で解析する。

otsubo 016〜020の1周期窓(1220_otsubo_sweep/frf_windows_04hz.py)と同じ処理: 5試行の波形を平均し、周期ごとの
調和係数からゲイン・位相を求める。コヒーレンスは同じ周期の試行間(5試行)で |ΣYU*|²/(Σ|U|²Σ|Y|²)。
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

SUBJECT, DATE, TRIALS = "kai", "20261222", range(6, 11)
CONDITION = "study_pilot_ap_0.2_0.4hz_sweep_20cm_s_5cycles_up"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    first = args.source / f"{DATE}_{SUBJECT}_{CONDITION.removeprefix('study_')}_{TRIALS[0]:03}"
    stimulus = json.loads(source_file(first, "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]
    time = np.arange(round(stimulus["duration_s"] * RATE) + 1) / RATE
    loaded = [load_trial(args.source, t, time, SUBJECT, DATE, CONDITION) for t in TRIALS]
    velocities = np.array([v for v, *_ in loaded])
    targets = np.array([t for _, t, *_ in loaded])
    if not np.isfinite(velocities).all() or not np.isfinite(targets).all():
        raise ValueError("Nonfinite waveform")

    color = "#176a78"
    for block in stimulus["frequency_blocks"]:
        f = block["frequency_hz"]
        mean = cycle_coefficients(time, velocities.mean(0), targets.mean(0), block)
        trial = np.array([cycle_coefficients(time, v, t, block) for v, t in zip(velocities, targets)])
        u, y = trial[..., 0], trial[..., 1]
        coherence = abs((y * u.conj()).mean(0)) ** 2 / ((abs(u) ** 2).mean(0) * (abs(y) ** 2).mean(0))
        response = mean[:, 1] * mean[:, 0].conj() / abs(mean[:, 0]) ** 2
        cycle = np.arange(1, len(response) + 1)
        table = pd.DataFrame(dict(cycle=cycle, gain_ms=1000 * abs(response), phase_deg=np.angle(response, deg=True),
                                  coherence_across_trials=coherence))
        table.to_csv(args.output / f"kai_sweep_{f:g}hz_1cycle.csv", index=False, float_format="%.9g", encoding="utf-8-sig")
        print(f, "Hz"); print(table.round(3).to_string(index=False))

        fig, (g, p, c) = plt.subplots(3, 1, sharex=True, figsize=(4.6, 6.2), layout="constrained")
        g.plot(cycle, table.gain_ms, "o-", color=color, linewidth=1.6, markersize=5)
        g.set(ylabel="ゲイン [ms]", ylim=(0, None))
        p.axhline(0, color="#8491a0", linewidth=.8, zorder=1)
        p.plot(cycle, table.phase_deg, "o", color=color, markersize=5)
        p.set(ylabel="位相 [°]", ylim=(-190, 190), yticks=[-180, -90, 0, 90, 180])
        c.plot(cycle, table.coherence_across_trials, "o-", color=color, linewidth=1.6, markersize=5)
        c.set(ylabel="試行間コヒーレンス γ²", ylim=(-.025, 1.025), yticks=np.linspace(0, 1, 5),
              xlabel=f"周期番号(1周期窓、{f:g} Hz区間)", xticks=cycle)
        for ax in (g, p, c):
            ax.set_axisbelow(True)
            ax.grid(color="#dce3eb", linewidth=.65)
            ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(args.output / f"kai_sweep_{f:g}hz_1cycle.svg")
        plt.close(fig)


if __name__ == "__main__":
    main()
