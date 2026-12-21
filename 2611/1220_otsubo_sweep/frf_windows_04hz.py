"""otsubo 016-020の0.2->0.4 Hz上昇スイープのうち、0.4 Hz区間(5周期)を3周期窓で解析する。

入力は刺激速度、出力は2 Hzローパスした目標重心変位。5試行の波形を平均してから、
周期ごとの調和係数を求め、3周期窓でゲイン・位相・コヒーレンスを出す(題目なしのSVG)。
コヒーレンスは窓内の3周期の係数から |Σ Y U*|² / (Σ|U|² Σ|Y|²)(1220_mura_kai/analyze.py と同じ定義)。
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from overlay import SUBJECT, TRIALS, RATE, SOURCE, load_trial, plt, source_file  # noqa: E402
from phase_windows import WINDOW_CYCLES as DEFAULT_WINDOW, cycle_coefficients  # noqa: E402

FREQUENCY = 0.4


def window_frf(coefficients, window):
    u, y = np.lib.stride_tricks.sliding_window_view(coefficients.T, window, axis=1)
    cross = np.mean(y * u.conj(), axis=1)
    input_power = np.mean(abs(u) ** 2, axis=1)
    output_power = np.mean(abs(y) ** 2, axis=1)
    response = cross / input_power
    return response, abs(cross) ** 2 / (input_power * output_power)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW, help="窓の周期数(既定3)")
    args = parser.parse_args()
    window = args.window

    meta_path = source_file(args.source / f"20261220_{SUBJECT}_pilot_ap_0.2_0.4hz_sweep_20cm_s_5cycles_up_016",
                            "metadata.json")
    stimulus = json.loads(meta_path.read_text(encoding="utf-8-sig"))["stimulus"]
    block, = [b for b in stimulus["frequency_blocks"] if b["frequency_hz"] == FREQUENCY]
    time = np.arange(round(stimulus["duration_s"] * RATE) + 1) / RATE
    loaded = [load_trial(args.source, trial, time) for trial in TRIALS]
    velocities = np.array([v for v, *_ in loaded])
    targets = np.array([t for _, t, *_ in loaded])
    velocity, target = velocities.mean(axis=0), targets.mean(axis=0)
    if not np.isfinite(velocities).all() or not np.isfinite(targets).all():
        raise ValueError("Nonfinite waveform")

    coefficients = cycle_coefficients(time, velocity, target, block)
    response, coherence = window_frf(coefficients, window)
    if window == 1:
        # 1周期窓では窓内の周期間コヒーレンスが常に1になるため、同じ周期の試行間(5試行)で計算する。
        trial = np.array([cycle_coefficients(time, v, t, block) for v, t in zip(velocities, targets)])
        u, y = trial[..., 0], trial[..., 1]
        coherence = abs((y * u.conj()).mean(0)) ** 2 / ((abs(u) ** 2).mean(0) * (abs(y) ** 2).mean(0))
    first = np.arange(1, len(response) + 1)
    center = first + (window - 1) / 2
    suffix = "" if window == DEFAULT_WINDOW else f"_{window}cycle"
    table = pd.DataFrame(dict(first_cycle=first, center_cycle=center, last_cycle=first + window - 1,
                              gain_ms=1000 * abs(response), phase_deg=np.angle(response, deg=True),
                              coherence=coherence))
    table.to_csv(args.output / f"frf_windows_04hz{suffix}.csv", index=False, float_format="%.9g", encoding="utf-8-sig")
    print(table.round(3).to_string(index=False))

    color = "#176a78"
    fig, (gain, phase, coh) = plt.subplots(3, 1, sharex=True, figsize=(4.6, 6.2), layout="constrained")
    gain.plot(center, table.gain_ms, "o-", color=color, linewidth=1.6, markersize=5)
    gain.set(ylabel="ゲイン [ms]", ylim=(0, None))
    phase.axhline(0, color="#8491a0", linewidth=.8, zorder=1)
    phase.plot(center, table.phase_deg, "o", color=color, markersize=5)
    phase.set(ylabel="位相 [°]", ylim=(-190, 190), yticks=[-180, -90, 0, 90, 180])
    coh.plot(center, table.coherence, "o-", color=color, linewidth=1.6, markersize=5)
    coh.set(ylabel="コヒーレンス γ²" if window != 1 else "試行間コヒーレンス γ²", ylim=(-.025, 1.025), yticks=np.linspace(0, 1, 5),
            xlabel=f"{window}周期窓の中央周期(0.4 Hz区間内)", xticks=center)
    for ax in (gain, phase, coh):
        ax.set_axisbelow(True)
        ax.grid(color="#dce3eb", linewidth=.65)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.output / f"otsubo_sweep_up_016-020_mean_lp2_frf_04hz{suffix}.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
