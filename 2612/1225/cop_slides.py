"""20261225_全体進捗報告の「目標重心変位」グラフを、COP(AP)の時系列に差し替えるための図を再生成する。

COP(AP) = (Mx - origin_below*Fy)/Fz [mm]（2611/1223_cop_movie/cop_lpf2hz.py と同じ定義・時刻合わせ）
  → 100 Hz格子へ線形補間 → 記録全体に2 Hz LPF（4次バターワース・ゼロ位相 sosfiltfilt）
  → 刺激前 -3〜-1 s の平均を引いてゼロ点補正。
図のレイアウトは元スクリプト（1220_mura_kai/analyze.py, 2612/1224/*_combined.py,
1221_suzuki_sweep/analyze.py, 1222_kai_mori/overlay_mori.py）と同じで、目標重心変位の行だけCOPに置き換える。
出力: 2612/1225/cop_slides/{waveforms,overlay,sine_and_sweep,sweep}/*.svg(.png)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parent
ALL = HERE.parents[1]
sys.path.insert(0, str(ALL / "2611" / "261130"))
from analyze_1208_com import plt  # noqa: E402  (Meiryo, Agg)

SOURCE = ALL / "research_sync/recordings/saved"
RATE = 100
OUT = HERE / "cop_slides"
SOS = butter(4, 2, fs=RATE, output="sos")
VIS, TGT = "#626d78", "#176a78"
LABEL = "COP前後変位 [mm]"
LEG = "COP前後変位"
plt.rcParams["svg.fonttype"] = "path"

SINE_TRIALS = {"mura": {0.2: range(1, 6), 0.4: range(6, 11)}, "kai": {0.2: range(1, 6), 0.4: range(6, 11)},
               "otsubo": {0.2: range(10, 15), 0.4: range(11, 16)}}
SINE_CYCLES = 15
SWEEP = {"kai": ("20261222", range(6, 11), "pilot_ap_0.2_0.4hz_sweep_20cm_s_5cycles_up"),
         "otsubo": ("20261220", range(16, 21), "pilot_ap_0.2_0.4hz_sweep_20cm_s_5cycles_up"),
         "suzuki_ta": ("20261221", range(1, 11), "pilot_ap_0.1_0.5hz_sweep_20cm_s_5cycles_up"),
         "mori": ("20261222", range(1, 11), "pilot_ap_0.1_0.5hz_sweep_20cm_s_5cycles_up")}


def sf(folder, suffix):
    return folder / f"{folder.name}_{suffix}"


def load_trial(folder, time, subject, trial):
    """time[s]の格子上の (刺激変位[m], 刺激速度[m/s], COP(AP)[mm], metadata)。"""
    meta = json.loads(sf(folder, "metadata.json").read_text(encoding="utf-8-sig"))
    assert meta["termination"] == "complete" and meta["participant"]["subject"] == subject \
        and meta["participant"]["trial_number"] == trial, folder.name
    q = pd.read_csv(sf(folder, "quest.csv"))
    b = pd.read_csv(sf(folder, "combalance.csv"))
    qt, el = q.pc_mapped_time_s.to_numpy(), q.stimulus_elapsed_s.to_numpy()
    slope, off = np.polyfit(qt - qt[0], el, 1)
    ct = (b.pc_estimated_sample_time_s.to_numpy() - qt[0]) * slope + off
    ob = -float(meta["device_parameters"]["FpAz0"])
    cop = 1000 * ((b.sensor_Mx_Nm - ob * b.sensor_Fy_N) / b.sensor_Fz_N).to_numpy()
    g = np.arange(np.ceil(ct[0] * RATE), np.floor(ct[-1] * RATE) + 1) / RATE
    low = sosfiltfilt(SOS, np.interp(g, ct, cop))
    low -= low[(g >= -3) & (g < -1)].mean()
    dur = meta["stimulus"]["duration_s"]
    assert ct[0] <= -3 and ct[-1] >= dur, folder.name
    return (np.interp(time, el, q.ap_displacement_m.to_numpy(), left=0),
            np.interp(time, el, q.ap_velocity_m_s.to_numpy(), left=0),
            np.interp(time, g, low), meta)


def sine(subject, f, time=None):
    time = np.arange(round(SINE_CYCLES / f * RATE)) / RATE if time is None else time
    out = [load_trial(SOURCE / f"20261220_{subject}_pilot_ap_single_sine_20cm_s_{f}hz_15cycles_{n:03}", time, subject, n)[:3]
           for n in SINE_TRIALS[subject][f]]
    return time, np.array(out)  # (trial, [disp, vel, cop], N)


def sweep(subject, time=None):
    date, trials, cond = SWEEP[subject]
    meta = json.loads(sf(SOURCE / f"{date}_{subject}_{cond}_{trials[0]:03}", "metadata.json").read_text(encoding="utf-8-sig"))
    stim = meta["stimulus"]
    time = np.arange(round(stim["duration_s"] * RATE) + 1) / RATE if time is None else time
    out = [load_trial(SOURCE / f"{date}_{subject}_{cond}_{n:03}", time, subject, n)[:3] for n in trials]
    return time, np.array(out), stim


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(color="#dce3eb", linewidth=.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9eacb9")


def save(fig, folder, name):
    d = OUT / folder
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.svg")
    fig.savefig(d / f"{name}.png", dpi=160)
    plt.close(fig)


def plot_waveforms(time, w, f, glimits, name):
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7), layout="constrained")
    labels = ("刺激変位 [cm]", "刺激速度 [cm/s]", LABEL)
    scales = (100, 100, 1)
    limits = (glimits[0], glimits[1], 1.1 * np.abs(w[:, 2]).max())
    for ax, label, scale, limit, v in zip(axes, labels, scales, limits, w.transpose(1, 0, 2)):
        lines = ax.plot(time, scale * v.T, color=TGT, alpha=.23, linewidth=.85)
        mean, = ax.plot(time, scale * v.mean(axis=0), color=TGT, linewidth=1.7)
        lim = limit * (1 if scale == 1 else scale)
        ax.set(ylabel=label, ylim=(-lim, lim))
        style(ax)
    axes[-1].legend([lines[0], mean], ["各試行", "5試行平均"], loc="upper right", ncols=2)
    axes[-1].set(xlabel="刺激開始からの時間 [s]", xlim=(0, SINE_CYCLES / f))
    save(fig, "waveforms", name)


def plot_overlay(time, w, f, name):
    vel, cop = w[:, 1].mean(axis=0), w[:, 2].mean(axis=0)
    fig, left = plt.subplots(figsize=(10, 3.8), layout="constrained")
    right = left.twinx()
    stimulus, = left.plot(time, 100 * vel, color=VIS, linestyle="--", linewidth=1.2, label="刺激速度")
    response, = right.plot(time, cop, color=TGT, linewidth=1.6, label=f"{LEG}（5試行平均）")
    left.set(xlabel="刺激開始からの時間 [s]", xlim=(0, SINE_CYCLES / f), ylabel="刺激速度 [cm/s]",
             ylim=(-100 * 1.1 * np.abs(vel).max(),) * 1 + (100 * 1.1 * np.abs(vel).max(),))
    lim = 1.1 * np.abs(cop).max()
    right.set(ylabel=LABEL, ylim=(-lim, lim))
    for ax, color in ((left, VIS), (right, TGT)):
        ax.yaxis.label.set_color(color)
        ax.tick_params(axis="y", colors=color)
        ax.spines["top"].set_visible(False)
    left.set_axisbelow(True)
    left.grid(axis="x", color="#dce3eb", linewidth=.65)
    left.axhline(0, color="#dce3eb", linewidth=.65, zorder=0)
    right.legend(handles=[stimulus, response], loc="lower center", bbox_to_anchor=(.5, 1), ncols=2, frameon=False)
    save(fig, "overlay", name)


def draw(ax, t, vel, cop, limit, xmax, shade=(), hide_left=False):
    right = ax.twinx()
    stim, = ax.plot(t, 100 * vel.mean(axis=0), color=VIS, linestyle="--", linewidth=1.2)
    trials = right.plot(t, cop.T, color=TGT, alpha=.22, linewidth=.8, zorder=1)
    mean, = right.plot(t, cop.mean(axis=0), color=TGT, linewidth=1.8, zorder=3)
    for s, e in shade:
        ax.axvspan(s, e, color="#e9edf2", zorder=0)
    ax.set(xlim=(0, xmax), ylim=(-25, 25), xlabel="刺激開始からの時間 [s]", ylabel="刺激速度 [cm/s]")
    right.set(ylim=(-limit, limit), ylabel=LABEL)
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


def sine_and_sweep(subject):
    """0.2/0.4 Hz 単一正弦(最初の5周期、上)と 0.2→0.4 Hz 上昇スイープ(下)を共通の時間スケールで並べる。"""
    fig = plt.figure(figsize=(14, 7.6))
    W, L, B = .84, .06, .08
    scale, h, rows = W / 41, .36, (.57, B)
    time, sw, stim = sweep(subject)
    dur = stim["duration_s"]
    sv, sc = sw[:, 1], sw[:, 2]
    sines = {}
    for f in (.2, .4):
        t, w = sine(subject, f)
        n = int(np.searchsorted(t, 5 / f - 1e-9))
        sines[f] = t[:n], w[:, 1, :n], w[:, 2, :n]
    limit = 1.1 * max([np.abs(sc).max()] + [np.abs(x[2]).max() for x in sines.values()])
    handles = draw(fig.add_axes([L, rows[1], scale * dur, h]), time, sv, sc, limit, dur, shade=stim["transition_intervals_s"])
    for f, start, hide in ((.2, 0, False), (.4, dur - 5 / .4, True)):
        t, v, y = sines[f]
        draw(fig.add_axes([L + scale * start, rows[0], scale * 5 / f, h]), t, v, y, limit, 5 / f, hide_left=hide)
    fig.legend(handles, ["刺激速度", f"{LEG}（5試行平均）", "各試行（5試行）"], loc="upper center",
               ncols=3, frameon=False, bbox_to_anchor=(.5, .985))
    save(fig, "sine_and_sweep", f"{subject}_sine_and_sweep")


def sweep_overlay(subject):
    time, sw, stim = sweep(subject)
    n = len(sw)
    vel, cop = sw[:, 1], sw[:, 2]
    fig, left = plt.subplots(figsize=(12, 4.2), layout="constrained")
    right = left.twinx()
    s, = left.plot(time, 100 * vel.mean(axis=0), color=VIS, linestyle="--", linewidth=1.1)
    trials = right.plot(time, cop.T, color=TGT, alpha=.18, linewidth=.7)
    mean, = right.plot(time, cop.mean(axis=0), color=TGT, linewidth=1.6)
    for a, b in stim["transition_intervals_s"]:
        left.axvspan(a, b, color="#e9edf2", zorder=0)
    left.set(xlabel="刺激開始からの時間 [s]", xlim=(0, stim["duration_s"]), ylabel="刺激速度 [cm/s]", ylim=(-25, 25))
    lim = 1.1 * np.abs(cop).max()
    right.set(ylabel=LABEL, ylim=(-lim, lim))
    for ax, color in ((left, VIS), (right, TGT)):
        ax.yaxis.label.set_color(color)
        ax.tick_params(axis="y", colors=color)
        ax.spines["top"].set_visible(False)
    left.axhline(0, color="#dce3eb", linewidth=.65, zorder=0)
    left.grid(axis="x", color="#dce3eb", linewidth=.65)
    left.set_axisbelow(True)
    right.legend(handles=[s, mean, trials[0]], labels=["刺激速度", f"{LEG}（2 Hz LPF、{n}試行平均）", "各試行"],
                 loc="lower center", bbox_to_anchor=(.5, 1), ncols=3, frameon=False)
    save(fig, "sweep", f"{subject}_sweep_overlay")


def main():
    data = {(s, f): sine(s, f) for s in SINE_TRIALS for f in (.2, .4)}
    glimits = 1.10 * np.max([np.abs(w[:, :2]).max(axis=(0, 2)) for _, w in data.values()], axis=0)
    for (s, f), (time, w) in data.items():
        plot_waveforms(time, w, f, glimits, f"{s}_{f:.1f}hz")
        plot_overlay(time, w, f, f"{s}_{f:.1f}hz")
    for s in ("kai", "otsubo"):
        sine_and_sweep(s)
    for s in ("suzuki_ta", "mori"):
        sweep_overlay(s)


if __name__ == "__main__":
    main()
