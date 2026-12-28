"""otsubo: 0.2 / 0.4 Hz single-sine (first 5 cycles, top) and 0.2->0.4 Hz up-sweep (bottom) on a common time scale."""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SWEEP = HERE.parents[1] / "2611" / "1220_otsubo_sweep"
sys.path.insert(0, str(HERE.parents[1] / "2611" / "1220_mura_kai"))
from analyze import TRIALS as SINE_TRIALS, load_waveforms, plt, stimulus_time  # noqa: E402
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("otsubo_sweep_overlay", SWEEP / "overlay.py")
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)
SOURCE, RATE, source_file = sweep.SOURCE, sweep.RATE, sweep.source_file

VIS, TGT = "#626d78", "#176a78"


def draw(ax, t, vel, tgt, limit, xmax, shade=(), hide_left=False):
    right = ax.twinx()
    stim, = ax.plot(t, 100 * vel.mean(axis=0), color=VIS, linestyle="--", linewidth=1.2)
    trials = right.plot(t, 1000 * tgt.T, color=TGT, alpha=.22, linewidth=.8, zorder=1)
    mean, = right.plot(t, 1000 * tgt.mean(axis=0), color=TGT, linewidth=1.8, zorder=3)
    for s, e in shade:
        ax.axvspan(s, e, color="#e9edf2", zorder=0)
    ax.set(xlim=(0, xmax), ylim=(-25, 25), xlabel="刺激開始からの時間 [s]", ylabel="刺激速度 [cm/s]")
    right.set(ylim=(-limit, limit), ylabel="目標重心変位 [mm]")
    for a, c in ((ax, VIS), (right, TGT)):
        a.yaxis.label.set_color(c)
        a.tick_params(axis="y", colors=c)
        a.spines["top"].set_visible(False)
    if hide_left:
        ax.set_ylabel("")
        ax.tick_params(axis="y", labelleft=False)
    ax.axhline(0, color="#dce3eb", linewidth=.65, zorder=0)
    ax.grid(axis="x", color="#dce3eb", linewidth=.65)
    ax.set_axisbelow(True)
    return stim, mean, trials[0]


def main():
    fig = plt.figure(figsize=(14, 7.6))
    W, L, B = .84, .06, .08
    scale = W / 41  # figure-fraction per second, identical in all panels
    h = .36
    rows = (.57, B)
    # sweep
    meta = json.loads(source_file(SOURCE / "20261220_otsubo_pilot_ap_0.2_0.4hz_sweep_20cm_s_5cycles_up_016",
                                  "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]
    dur = meta["duration_s"]
    time = np.arange(round(dur * RATE) + 1) / RATE
    loaded = [sweep.load_trial(SOURCE, k, time) for k in sweep.TRIALS]
    sv, st = np.array([v for v, *_ in loaded]), np.array([x for _, x, *_ in loaded])
    sine = {}
    for f in (.2, .4):
        t = stimulus_time(f)
        w = load_waveforms(SOURCE, "otsubo", f, t, {.2: range(10, 15), .4: range(11, 16)}[f], target_com=True)
        n = int(np.searchsorted(t, 5 / f - 1e-9))
        sine[f] = t[:n], w[:, 1, :n], w[:, 2, :n]
    limit = 1.1 * 1000 * max([np.abs(st).max()] + [np.abs(x[2]).max() for x in sine.values()])

    handles = draw(fig.add_axes([L, rows[1], scale * dur, h]), time, sv, st, limit, dur,
                   shade=meta["transition_intervals_s"])
    # top panels sit above the matching part of the sweep: 0.2 Hz over 0-25 s, 0.4 Hz over the last 12.5 s
    for f, start, hide in ((.2, 0, False), (.4, dur - 5 / .4, True)):
        t, v, y = sine[f]
        draw(fig.add_axes([L + scale * start, rows[0], scale * 5 / f, h]), t, v, y, limit, 5 / f, hide_left=hide)
    fig.legend(handles, ["刺激速度", "目標重心変位（5試行平均）", "各試行（5試行）"], loc="upper center",
               ncols=3, frameon=False, bbox_to_anchor=(.5, .985))
    for ext in ("png", "svg"):
        fig.savefig(HERE / f"otsubo_sine_and_sweep.{ext}", dpi=160)


if __name__ == "__main__":
    main()
