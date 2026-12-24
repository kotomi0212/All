"""試行平均の床反力由来COM変位 x_b から、固定支持面のPD(遅延付き)とボディの逆演算(C_P^-1相当)で目標COM x̄_b に書き換える。
x̄_b(t) = x_b(t) + [K_d dx_b/dt(t) + {d²x_b/dt² - G_g x_b}(t+t_d)] / K_p   (docs/handover/models.md §2、plot_reconstructed_target_com.reconstruct の orders=(0,))
K_p=10.53 s^-2, K_d=3.97 s^-1, t_d=0.155 s, G_g=m_b g/(J_b/l_b+m_b l_b)。平滑は0.70 Hz 6次バターワース(ゼロ位相)＋Savitzky-Golay微分(同コード)。
x_b = (Mx - c Fy)/(m_b g)（com_mean.py と同じ）。端の影響を避けるため刺激前5 s〜終了後10 sの記録で平均・逆演算し、刺激区間0〜終了を表示、-3〜-1 sの平均を原点にする。"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "261130"))
import cop_movie as m
from overlay import SOURCE, source_file
from plot_reconstructed_target_com import reconstruct, GRAVITY
from plot_grid_ap_com import DEFAULT_DELAY

RATE = m.RATE
HERE = Path(__file__).resolve().parent
TR = {"suzuki_ta": ("20261221", range(1, 11)), "mori": ("20261222", range(1, 11)),
      "otsubo": ("20261222", range(11, 19)), "seguchi": ("20261222", range(101, 109))}


def xb_trial(s, date, t):
    folder = SOURCE / f"{date}_{s}_{m.CONDITION.removeprefix('study_')}_{t:03}"
    meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig")); assert meta["termination"] == "complete"
    dur = meta["stimulus"]["duration_s"]
    q = pd.read_csv(source_file(folder, "quest.csv")); b = pd.read_csv(source_file(folder, "combalance.csv"))
    qt, el = q.pc_mapped_time_s.to_numpy(), q.stimulus_elapsed_s.to_numpy()
    sl, off = np.polyfit(qt - qt[0], el, 1); tc = (b.pc_estimated_sample_time_s.to_numpy() - qt[0]) * sl + off
    mass = meta["weight_estimate"]["body_mass_kg"]; h = meta["participant"]["height_cm"] / 100
    mb, lb, jb = .978 * mass, .513 * h, .0473 * mass * h ** 2
    c = -float(meta["device_parameters"]["FpAz0"]) + jb / (mb * lb) + .039 * h + lb
    x = ((b.sensor_Mx_Nm - c * b.sensor_Fy_N) / (mb * GRAVITY)).to_numpy()
    full = np.arange(-5 * RATE, round((dur + 10) * RATE) + 1) / RATE
    xi = np.interp(full, tc, x, left=np.nan, right=np.nan)
    return full, xi - np.nanmean(xi[(full >= -3) & (full < -1)]), dur, mb * GRAVITY / (jb / lb + mb * lb)


res = {}
for s, (date, trials) in TR.items():
    xs, gs = [], []
    for t in trials:
        full, xi, dur, g = xb_trial(s, date, t); xs.append(xi); gs.append(g)
    mean = np.mean(xs, 0); ok = np.isfinite(mean)
    time, pos = full[ok], mean[ok]
    xbar, = reconstruct(time, pos, float(np.mean(gs)), DEFAULT_DELAY, orders=(0,))
    base = (time >= -3) & (time < -1)
    xbar = xbar - np.nanmean(xbar[base])
    k = (time >= 0) & (time <= dur) & np.isfinite(xbar)
    res[s] = (time[k], 1000 * pos[k], 1000 * xbar[k], len(xs), float(np.mean(gs)))
    pd.DataFrame(dict(time_s=time[k], xb_mean_mm=res[s][1], xbar_b_mean_mm=res[s][2])).to_csv(HERE / f"mean_xb_xbar_{s}.csv", index=False, float_format="%.5g")
blocks = json.loads(source_file(SOURCE / f"20261222_mori_{m.CONDITION.removeprefix('study_')}_001", "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]["frequency_blocks"]
fig, axes = plt.subplots(2, 4, figsize=(24, 6.5), layout="constrained", sharex=True)
for j, (s, (t, xb, xbar, n, g)) in enumerate(res.items()):
    lim = 1.1 * max(np.abs(xb).max(), np.abs(xbar).max())
    for i, (y, lab) in enumerate([(xb, r"平均 $x_b$（床反力由来COM）[mm]"), (xbar, r"平均 $\bar{x}_b$（目標COM）[mm]")]):
        ax = axes[i, j]; ax.plot(t, y, color=m.COL[s], lw=1.6); ax.set_ylim(-lim, lim); ax.set_ylabel(lab, fontsize=9)
        for b in blocks: ax.axvline(b["analysis_interval_s"][0], color="#dce3eb", lw=.6, zorder=0)
        ax.axhline(0, color="#dce3eb", lw=.6); ax.set_xlim(0, t[-1]); ax.spines[["top", "right"]].set_visible(False)
    axes[0, j].set_title(f"{s}（n={n}、縦軸 ±{lim:.0f} mm）", color=m.COL[s]); axes[1, j].set_xlabel("時間 [s]")
fig.suptitle(r"試行平均の $x_b$（上）に $C_P^{-1}(s)$ 相当の逆演算を施した目標COM $\bar{x}_b$（下）  $\bar{x}_b=x_b+[K_d\dot{x}_b+\{\ddot{x}_b-G_gx_b\}(t+t_d)]/K_p$", fontsize=12)
fig.savefig(HERE / "mean_xb_xbar.png", dpi=80)
for s, (t, xb, xbar, n, g) in res.items(): print(s, "std xb/xbar", round(xb.std(), 2), round(xbar.std(), 2), "G_g", round(g, 2))
