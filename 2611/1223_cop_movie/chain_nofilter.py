"""フィルタなし版: 試行平均の COP(AP) → 床反力由来COM x_b → 目標COM x̄_b。ローパス・平滑は一切かけない。
x̄_b = x_b + [K_d dx_b/dt + {d²x_b/dt² - G_g x_b}(t+t_d)]/K_p、微分は100 Hz等間隔データの中心差分(np.gradient)、t+t_d は線形補間。
COP = (Mx - origin_below*Fy)/Fz、x_b = (Mx - c Fy)/(m_b g)。時刻合わせは cop_movie.py と同じ、-3〜-1 sの平均を原点にする(オフセット除去のみ)。"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "261130"))
import cop_movie as m
from overlay import SOURCE, source_file
from plot_reconstructed_target_com import GRAVITY, KP_NORM, KD_NORM
from plot_grid_ap_com import DEFAULT_DELAY

RATE = m.RATE
HERE = Path(__file__).resolve().parent
TR = {"suzuki_ta": ("20261221", range(1, 11)), "mori": ("20261222", range(1, 11)),
      "otsubo": ("20261222", range(11, 19)), "seguchi": ("20261222", range(101, 109))}


def trial(s, date, t):
    folder = SOURCE / f"{date}_{s}_{m.CONDITION.removeprefix('study_')}_{t:03}"
    meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig")); assert meta["termination"] == "complete"
    dur = meta["stimulus"]["duration_s"]
    q = pd.read_csv(source_file(folder, "quest.csv")); b = pd.read_csv(source_file(folder, "combalance.csv"))
    qt, el = q.pc_mapped_time_s.to_numpy(), q.stimulus_elapsed_s.to_numpy()
    sl, off = np.polyfit(qt - qt[0], el, 1); tc = (b.pc_estimated_sample_time_s.to_numpy() - qt[0]) * sl + off
    mass = meta["weight_estimate"]["body_mass_kg"]; h = meta["participant"]["height_cm"] / 100
    mb, lb, jb = .978 * mass, .513 * h, .0473 * mass * h ** 2
    ob = -float(meta["device_parameters"]["FpAz0"]); c = ob + jb / (mb * lb) + .039 * h + lb
    cop = ((b.sensor_Mx_Nm - ob * b.sensor_Fy_N) / b.sensor_Fz_N).to_numpy()
    xb = ((b.sensor_Mx_Nm - c * b.sensor_Fy_N) / (mb * GRAVITY)).to_numpy()
    full = np.arange(-5 * RATE, round((dur + 10) * RATE) + 1) / RATE
    out = []
    for x in (cop, xb):
        xi = np.interp(full, tc, x, left=np.nan, right=np.nan); out.append(xi - np.nanmean(xi[(full >= -3) & (full < -1)]))
    return full, out[0], out[1], dur, mb * GRAVITY / (jb / lb + mb * lb)


res = {}
for s, (date, trials) in TR.items():
    cs, xs, gs = [], [], []
    for t in trials:
        full, c, x, dur, g = trial(s, date, t); cs.append(c); xs.append(x); gs.append(g)
    cop, xb = np.mean(cs, 0), np.mean(xs, 0); ok = np.isfinite(xb) & np.isfinite(cop)
    time, cop, xb = full[ok], cop[ok], xb[ok]; dt = 1 / RATE
    d1 = np.gradient(xb, dt); d2 = np.gradient(d1, dt)
    G = float(np.mean(gs)); adv = np.interp(time + DEFAULT_DELAY, time[2:-2], (d2 - G * xb)[2:-2], left=np.nan, right=np.nan)
    xbar = xb + (KD_NORM * d1 + adv) / KP_NORM
    xbar = xbar - np.nanmean(xbar[(time >= -3) & (time < -1)])
    k = (time >= 0) & (time <= dur) & np.isfinite(xbar)
    res[s] = tuple(1000 * a[k] if i else a[k] for i, a in enumerate((time, cop, xb, xbar))) + (len(xs),)
    pd.DataFrame(dict(time_s=res[s][0], cop_ap_mean_mm=res[s][1], xb_mean_mm=res[s][2], xbar_b_mean_mm=res[s][3])).to_csv(HERE / f"chain_nofilter_{s}.csv", index=False, float_format="%.5g")
blocks = json.loads(source_file(SOURCE / f"20261222_mori_{m.CONDITION.removeprefix('study_')}_001", "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]["frequency_blocks"]
fig, axes = plt.subplots(3, 4, figsize=(24, 9), layout="constrained", sharex=True)
labs = ["平均COP(AP) [mm]", r"平均 $x_b$（床反力由来COM）[mm]", r"平均 $\bar{x}_b$（目標COM）[mm]"]
for j, (s, (t, cop, xb, xbar, n)) in enumerate(res.items()):
    lim = 1.1 * max(np.abs(cop).max(), np.abs(xb).max())
    for i, y in enumerate((cop, xb, xbar)):
        ax = axes[i, j]; ax.plot(t, y, color=m.COL[s], lw=.9); ax.set_ylabel(labs[i], fontsize=9)
        if i < 2: ax.set_ylim(-lim, lim)
        for b in blocks: ax.axvline(b["analysis_interval_s"][0], color="#dce3eb", lw=.6, zorder=0)
        ax.axhline(0, color="#dce3eb", lw=.6); ax.set_xlim(0, t[-1]); ax.spines[["top", "right"]].set_visible(False)
    axes[0, j].set_title(f"{s}（n={n}）", color=m.COL[s]); axes[2, j].set_xlabel("時間 [s]")
fig.suptitle("フィルタなし: 試行平均 COP(AP) → $x_b$ → $\\bar{x}_b$（微分は中心差分のみ。COP・$x_b$ は縦軸共通、$\\bar{x}_b$ は自動軸）", fontsize=12)
fig.savefig(HERE / "chain_nofilter.png", dpi=80)
for s, (t, cop, xb, xbar, n) in res.items(): print(s, "std cop/xb/xbar", [round(a.std(), 2) for a in (cop, xb, xbar)])
