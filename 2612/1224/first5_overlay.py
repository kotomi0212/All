"""kai 0.2/0.4 Hz single-sine target COM, first 5 cycles: stimulus velocity, 5 trials (faint) and their mean."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "2611" / "1220_mura_kai"))
from analyze import SOURCE, TRIALS, load_waveforms, plt, stimulus_time

SUBJECT, CYCLES5 = "kai", 5
visual_color, target_color = "#626d78", "#176a78"


def main():
    data = {}
    for f in (.2, .4):
        t = stimulus_time(f)
        data[f] = t, load_waveforms(SOURCE, SUBJECT, f, t, TRIALS[f], target_com=True)
    limit = 1.1 * 1000 * max(np.abs(w[:, 2]).max() for _, w in data.values())
    for f, (t, w) in data.items():
        n = round(CYCLES5 / f * 160) if False else int(np.searchsorted(t, CYCLES5 / f - 1e-9))
        t, w = t[:n], w[:, :, :n]
        fig, left = plt.subplots(figsize=(8, 4.2), layout="constrained")
        right = left.twinx()
        stim, = left.plot(t, 100 * w[:, 1].mean(axis=0), color=visual_color, linestyle=":", linewidth=1.2)
        trials = right.plot(t, 1000 * w[:, 2].T, color=target_color, alpha=.22, linewidth=.8, zorder=1)
        mean, = right.plot(t, 1000 * w[:, 2].mean(axis=0), color=target_color, linewidth=1.8, zorder=3)
        left.set(xlabel="刺激開始からの時間 [s]", xlim=(0, CYCLES5 / f), ylabel="刺激速度 [cm/s]", ylim=(-25, 25))
        right.set(ylabel="目標重心変位 [mm]", ylim=(-limit, limit))
        for ax, c in ((left, visual_color), (right, target_color)):
            ax.yaxis.label.set_color(c)
            ax.tick_params(axis="y", colors=c)
            ax.spines["top"].set_visible(False)
        left.axhline(0, color="#dce3eb", linewidth=.65, zorder=0)
        left.grid(axis="x", color="#dce3eb", linewidth=.65)
        left.set_axisbelow(True)
        right.legend([stim, mean, trials[0]], ["刺激速度", "目標重心変位（5試行平均）", "各試行（5試行）"],
                     loc="lower center", bbox_to_anchor=(.5, 1), ncols=3, frameon=False)
        for ext in ("png", "svg"):
            fig.savefig(HERE / f"kai_{f:.1f}hz_first5cycles.{ext}", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
