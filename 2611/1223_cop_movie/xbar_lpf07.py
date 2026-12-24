"""平均x_b(各試行のMx,Fyに2 Hz LPF→x_b→試行平均) → x̄_b。3段: ①x_b ②x̄_b(0.7 Hz LPFなし) ③x̄_b(x_bに0.7 Hz LPF、6次バターワース・ゼロ位相、をかけてから逆演算)。
x̄_b = x_b + [K_d dx_b/dt + {d²x_b/dt² - G_g x_b}(t+t_d)]/K_p。微分=100 Hz中心差分、t+t_d=線形補間。
端の影響を避けるため刺激前5 s〜終了後9.5 sの記録で平均・LPF・微分し、0〜刺激終了を表示。追加処理: 100 Hz補間、-3〜-1 s平均のオフセット除去(x_b、各試行)のみ。"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
import cop_movie as m
from overlay import SOURCE, source_file

RATE = m.RATE; HERE = Path(__file__).resolve().parent
SOS2 = butter(4, 2, fs=RATE, output="sos"); SOS07 = butter(6, 0.7, fs=RATE, output="sos")
KP, KD, TD, G = 10.53, 3.97, 0.155, 9.80665
TR = {"suzuki_ta": ("20261221", range(1, 11)), "mori": ("20261222", range(1, 11)),
      "otsubo": ("20261222", range(11, 19)), "seguchi": ("20261222", range(101, 109))}


def trial(s, date, t):
    folder = SOURCE / f"{date}_{s}_{m.CONDITION.removeprefix('study_')}_{t:03}"
    meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig")); assert meta["termination"] == "complete"
    dur = meta["stimulus"]["duration_s"]
    q = pd.read_csv(source_file(folder, "quest.csv")); b = pd.read_csv(source_file(folder, "combalance.csv"))
    qt, el = q.pc_mapped_time_s.to_numpy(), q.stimulus_elapsed_s.to_numpy()
    sl, off = np.polyfit(qt - qt[0], el, 1); tc = (b.pc_estimated_sample_time_s.to_numpy() - qt[0]) * sl + off
    M = meta["weight_estimate"]["body_mass_kg"]; h = meta["participant"]["height_cm"] / 100
    mb, lb, jb = .978 * M, .513 * h, .0473 * M * h ** 2
    c = -float(meta["device_parameters"]["FpAz0"]) + jb / (mb * lb) + .039 * h + lb
    tt = np.arange(np.ceil(tc[0] * RATE), np.floor(tc[-1] * RATE) + 1) / RATE
    mx, fy = (sosfiltfilt(SOS2, np.interp(tt, tc, b[k].to_numpy())) for k in ("sensor_Mx_Nm", "sensor_Fy_N"))
    x = (mx - c * fy) / (mb * G); x -= x[(tt >= -3) & (tt < -1)].mean()
    full = np.arange(-5 * RATE, round((dur + 9.5) * RATE) + 1) / RATE
    return full, np.interp(full, tt, x, left=np.nan, right=np.nan), dur, mb * G / (jb / lb + mb * lb), meta["stimulus"]


def cp_inv(t, x, Gg):
    dt = t[1] - t[0]; d1 = np.gradient(x, dt); d2 = np.gradient(d1, dt)
    adv = np.interp(t + TD, t[1:-1], (d2 - Gg * x)[1:-1], left=np.nan, right=np.nan)
    return x + (KD * d1 + adv) / KP


res = {}
for s, (date, trials) in TR.items():
    xs, gs = [], []
    for t in trials: full, x, dur, g, stim = trial(s, date, t); xs.append(x); gs.append(g)
    mean = np.mean(xs, 0); assert np.isfinite(mean).all(); Gg = float(np.mean(gs))
    xbar = cp_inv(full, mean, Gg); xbar07 = cp_inv(full, sosfiltfilt(SOS07, mean), Gg)
    k = (full >= 0) & (full <= dur) & np.isfinite(xbar)
    res[s] = (full[k], 1000 * mean[k], 1000 * xbar[k], 1000 * xbar07[k])
    pd.DataFrame(dict(time_s=full[k], xb_mean_mm=res[s][1], xbar_b_mm=res[s][2], xbar_b_lpf07_mm=res[s][3])).to_csv(HERE / f"xbar_lpf07_{s}.csv", index=False, float_format="%.5g")
blocks = stim["frequency_blocks"]
fig, axes = plt.subplots(3, 4, figsize=(24, 9), layout="constrained", sharex=True)
labs = [r"平均 $x_b$ [mm]", r"$\bar{x}_b$（0.7 Hz LPFなし）[mm]", r"$\bar{x}_b$（$x_b$に0.7 Hz LPF）[mm]"]
for j, (s, (t, *ys)) in enumerate(res.items()):
    lim = 1.1 * max(np.abs(ys[0]).max(), np.abs(ys[2]).max())
    for i, y in enumerate(ys):
        ax = axes[i, j]; ax.plot(t, y, color=m.COL[s], lw=1.4); ax.set_ylabel(labs[i], fontsize=9)
        if i != 1: ax.set_ylim(-lim, lim)
        for b in blocks: ax.axvline(b["analysis_interval_s"][0], color="#dce3eb", lw=.6, zorder=0)
        ax.axhline(0, color="#dce3eb", lw=.6); ax.set_xlim(0, t[-1]); ax.spines[["top", "right"]].set_visible(False)
    axes[0, j].set_title(f"{s}（①③の縦軸 ±{lim:.0f} mm、②は自動）", color=m.COL[s]); axes[2, j].set_xlabel("時間 [s]")
    print(s, "std", [round(float(np.std(y)), 2) for y in ys])
fig.suptitle(r"$\bar{x}_b=x_b+[K_d\dot{x}_b+\{\ddot{x}_b-G_gx_b\}(t+t_d)]/K_p$：0.7 Hz LPFなし（中）／あり（下）", fontsize=12)
plt.rcParams["svg.fonttype"] = "none"
fig.savefig(HERE / "xbar_lpf07.png", dpi=80); fig.savefig(HERE / "xbar_lpf07.svg")
