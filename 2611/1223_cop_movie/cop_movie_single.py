"""単一正弦 0.2 Hz / 0.4 Hz(15周期)の動画。上=刺激速度の時刻歴(全員共通)、下=被験者1〜3(mura, kai, otsubo)の代表試行のCOP軌跡(ML-AP平面)。
波形・軌跡は最初から全部描いておき、赤点が現在時刻を示す。代表試行=同条件5試行のうちCOP(AP)波形の試行平均からのRMS偏差が最小のもの。
COP定義・前処理(5 Hz LPF、刺激直前-1〜0 s平均を原点)は cop_movie.py と同じ。ML符号は暫定。"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from scipy.signal import butter, sosfiltfilt
import cop_movie as m
from overlay import SOURCE, source_file

HERE = Path(__file__).resolve().parent
RATE, FPS = m.RATE, 25
COND = "pilot_ap_single_sine_20cm_s_{f}hz_15cycles"
TRIALS = {"mura": {0.2: range(1, 6), 0.4: range(6, 11)}, "kai": {0.2: range(1, 6), 0.4: range(6, 11)},
          "otsubo": {0.2: range(10, 15), 0.4: range(11, 16)}}
COL = "#176a78"


def load(subject, f, trial):
    folder = SOURCE / f"20261220_{subject}_{COND.format(f=f)}_{trial:03}"
    meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig")); assert meta["termination"] == "complete"
    dur = meta["stimulus"]["frequency_blocks"][0]["analysis_interval_s"][1]
    q = pd.read_csv(source_file(folder, "quest.csv")); b = pd.read_csv(source_file(folder, "combalance.csv"))
    qt, el = q.pc_mapped_time_s.to_numpy(), q.stimulus_elapsed_s.to_numpy()
    sl, off = np.polyfit(qt - qt[0], el, 1); t = (b.pc_estimated_sample_time_s.to_numpy() - qt[0]) * sl + off
    ob = -float(meta["device_parameters"]["FpAz0"]); fz = b.sensor_Fz_N.to_numpy()
    sigs = [(b.sensor_Mx_Nm - ob * b.sensor_Fy_N).to_numpy() / fz, (b.sensor_My_Nm + ob * b.sensor_Fx_N).to_numpy() / fz]
    tt = np.arange(t[0], t[-1], 1 / RATE); sos = butter(4, 5, fs=RATE, output="sos"); out = []
    grid = np.arange(0, dur + 1e-9, 1 / FPS)
    for x in sigs:
        xs = sosfiltfilt(sos, np.interp(tt, t, x)); out.append(np.interp(grid, tt, 1000 * (xs - xs[(tt >= -1) & (tt < 0)].mean())))
    vel = np.interp(grid, el, q.ap_velocity_m_s.to_numpy(), left=0, right=0)
    return grid, out[0], out[1], 100 * vel


def make(f):
    info, rows = {}, []
    for s, tr in TRIALS.items():
        loaded = {t: load(s, f, t) for t in tr[f]}
        aps = np.array([v[1] for v in loaded.values()])
        best = list(tr[f])[int(np.sqrt(((aps - aps.mean(0)) ** 2).mean(1)).argmin())]
        info[s] = (best, *loaded[best]); rows.append(dict(subject=s, frequency_hz=f, trial=best))
    grid, vel = info["mura"][1], info["mura"][4]
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 2.1], left=.06, right=.98, top=.9, bottom=.08, hspace=.3, wspace=.25)
    fig.suptitle(f"単一正弦 {f:g} Hz（速度片振幅 0.20 m/s、15周期）", fontsize=15)
    clock = fig.text(.98, .945, "", ha="right", fontsize=12)
    av = fig.add_subplot(gs[0, :]); av.plot(grid, vel, color=COL, lw=1.4)
    av.set(xlim=(0, grid[-1]), ylim=(-25, 25), xlabel="刺激開始からの時間 [s]", ylabel="刺激速度 [cm/s]")
    dv, = av.plot([], [], "o", color="#d62f2f", ms=9, zorder=5); av.axhline(0, color="#dce3eb", lw=.7)
    dots = []
    for k, (s, (trial, g, ap, ml, _)) in enumerate(info.items()):
        ax = fig.add_subplot(gs[1, k])
        lim = 1.1 * max(np.abs(ap).max(), np.abs(ml).max())
        ax.plot(ml, ap, color=COL, lw=.9, alpha=.8); ax.plot(ml[0], ap[0], "s", color="k", ms=5)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xlabel="ML [mm]", title=f"被験者{k + 1}（試行{trial}）")
        if k == 0: ax.set_ylabel("COP AP [mm]（上=前）")
        ax.axhline(0, color="#dce3eb", lw=.7); ax.axvline(0, color="#dce3eb", lw=.7)
        dots.append((ax.plot([], [], "o", color="#d62f2f", ms=9, zorder=5)[0], ml, ap))
    for ax in fig.axes: ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#eef1f5", lw=.6)
    fig.text(.06, .015, "赤点=現在時刻、■=開始位置。COPは刺激直前1秒(-1〜0 s)の平均を原点、5 Hz LPF。ML方向の符号は暫定。", fontsize=9, color="#666")
    out = HERE / f"cop_single_sine_{f:.1f}hz.mp4"
    with FFMpegWriter(fps=FPS, bitrate=4000, extra_args=["-pix_fmt", "yuv420p"]).saving(fig, str(out), dpi=100) as w:
        for i in range(len(grid)):
            dv.set_data([grid[i]], [vel[i]])
            for d, ml, ap in dots: d.set_data([ml[i]], [ap[i]])
            clock.set_text(f"t = {grid[i]:5.1f} s"); w.grab_frame()
    print("saved", out, rows)


if __name__ == "__main__":
    for f in (0.2, 0.4): make(f)
