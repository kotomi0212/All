"""刺激速度と目標重心変位(8試行)を重ねた時刻歴。otsubo / seguchi (12/22)。"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1220_otsubo_sweep")); sys.path.insert(0, str(HERE.parent / "261130"))
from overlay import RATE, SOURCE, load_trial, plt, source_file
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
COND = "study_pilot_ap_0.1_0.5hz_sweep_20cm_s_5cycles_up"
SUBJ = {"otsubo": ("20261222", range(11, 19)), "seguchi": ("20261222", range(101, 109))}
data = {}
for sub, (date, trials) in SUBJ.items():
    folder = SOURCE / f"{date}_{sub}_{COND.removeprefix('study_')}_{trials[0]:03}"
    stim = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]
    time = np.arange(round(stim["duration_s"] * RATE) + 1) / RATE
    L = [load_trial(SOURCE, t, time, sub, date, COND) for t in trials]
    data[sub] = (time, np.array([v for v, *_ in L]), np.array([t for _, t, *_ in L]), stim)
    print(sub, "速度 max", np.abs(data[sub][1]).max(), "変位 max[mm]", np.abs(data[sub][2]).max() * 1000)
UC, YC = "#176a78", "#d44c17"

def draw(ax, time, U, Y, m=None, lw=1.3):
    ax2 = ax.twinx(); sl = slice(None) if m is None else m
    ax.plot(time[sl], U.mean(0)[sl] * 100, color=UC, lw=lw, label="刺激速度")
    for y in Y: ax2.plot(time[sl], y[sl] * 1000, color=YC, lw=.5, alpha=.35)
    ax2.plot(time[sl], Y.mean(0)[sl] * 1000, color=YC, lw=lw, label="目標重心変位(8試行平均)")
    ax.set_ylabel("刺激速度 [cm/s]", color=UC); ax2.set_ylabel("目標重心変位 [mm]", color=YC)
    ax.grid(color="#dce3eb", lw=.5); ax.spines[["top"]].set_visible(False); ax2.spines[["top"]].set_visible(False)
    return ax2

fig, axes = plt.subplots(2, 1, figsize=(14, 7.5), layout="constrained")
for ax, (sub, (time, U, Y, stim)) in zip(axes, data.items()):
    draw(ax, time, U, Y, lw=1)
    for b in stim["frequency_blocks"]:
        s, e = b["analysis_interval_s"]; ax.axvspan(s, e, color="#cfe3f0", alpha=.25, lw=0)
        ax.text((s + e) / 2, ax.get_ylim()[1], f"{b['frequency_hz']:g} Hz", ha="center", va="top", fontsize=9)
    ax.set_title(sub)
axes[-1].set_xlabel("時間 [s]"); fig.savefig(HERE / "timeseries_overlay_otsubo_seguchi.png", dpi=140)

fig, axes = plt.subplots(2, 5, figsize=(17, 6.5), layout="constrained")
for i, (sub, (time, U, Y, stim)) in enumerate(data.items()):
    for j, b in enumerate(stim["frequency_blocks"]):
        s, e = b["analysis_interval_s"]; m = (time >= s) & (time <= e)
        ax2 = draw(axes[i, j], time, U, Y, m)
        axes[i, j].set_title(f"{sub} {b['frequency_hz']:g} Hz", fontsize=9)
        if j: axes[i, j].set_ylabel(""); ax2.set_ylabel("")
fig.savefig(HERE / "timeseries_overlay_otsubo_seguchi_blocks.png", dpi=130)
