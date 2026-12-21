"""Plot displacement and velocity of the main-experiment 0.1->0.5 Hz up-sweep, evaluated with the Quest waveform.js."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "2611" / "261130"))
from analyze_1208_com import plt
from research_sync.trial_stimuli import select_stimulus

CONDITION = "study_pilot_ap_0.1_0.5hz_sweep_20cm_s_5cycles_up"
STEP_S = 0.01


def evaluate(profile, times):
    code = ("const {evaluate}=require('./research_sync/waveform.js');const [c,t]=JSON.parse(require('fs').readFileSync(0,'utf8'));"
            "console.log(JSON.stringify(t.map(x=>{const s=evaluate(x,c);return [s.x,s.v]})))")
    out = subprocess.run(["node", "-e", code], input=json.dumps([profile, times.tolist()]), text=True,
                         capture_output=True, check=True, cwd=ROOT).stdout
    return np.array(json.loads(out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    profile = select_stimulus({}, CONDITION)
    duration = profile["duration_s"]
    times = np.arange(0, round(duration / STEP_S) + 1) * STEP_S
    displacement, velocity = evaluate(profile, times).T

    color = "#176a78"
    # Set (instantaneous) frequency: plateau value, half-cosine in each transition.
    frequency = np.empty_like(times)
    blocks = profile["frequency_blocks"]
    for index, block in enumerate(blocks):
        start, end = block["analysis_interval_s"]
        frequency[(times >= start) & (times <= end)] = block["frequency_hz"]
        if index < len(blocks) - 1:
            f0, f1 = block["frequency_hz"], blocks[index + 1]["frequency_hz"]
            t1 = blocks[index + 1]["analysis_interval_s"][0]
            use = (times > end) & (times < t1)
            frequency[use] = f0 + (f1 - f0) * (1 - np.cos(np.pi * (times[use] - end) / (t1 - end))) / 2
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7.6), layout="constrained")
    for ax, values, label, scale in ((axes[0], displacement, "刺激変位 [cm]", 100),
                                     (axes[1], velocity, "刺激速度 [cm/s]", 100),
                                     (axes[2], frequency, "刺激周波数 [Hz]", 1)):
        ax.plot(times, scale * values, color=color, linewidth=1.3)
        ax.set(ylabel=label)
        ax.set_axisbelow(True)
        ax.grid(color="#dce3eb", linewidth=.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9eacb9")
        for start, end in profile["transition_intervals_s"]:
            ax.axvspan(start, end, color="#e9edf2", zorder=0)
    axes[1].axhline(0, color="#8491a0", linewidth=.8, zorder=1)
    axes[1].set(ylim=(-22, 22))
    axes[2].set(xlabel="刺激開始からの時間 [s]", xlim=(0, duration), ylim=(0, .6), yticks=np.arange(0, .61, .1))
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / "up_displacement_velocity_frequency.svg")
    fig.savefig(args.output / "up_displacement_velocity_frequency.png", dpi=160)
    print("duration", duration, "end position [cm]", 100 * displacement[-1], "max|v|", np.abs(velocity).max())
    print("blocks", [(b["frequency_hz"], b["analysis_interval_s"]) for b in profile["frequency_blocks"]])


if __name__ == "__main__":
    main()
