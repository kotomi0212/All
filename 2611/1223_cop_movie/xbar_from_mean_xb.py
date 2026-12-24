"""平均x_b(xb_trials_lpf2hz_*.csv の mean、各試行にMx,Fy 2 Hz LPF済み)に C_P^-1(s) 相当の逆演算を適用し目標COM x̄_b を求める。
x̄_b(t) = x_b(t) + [K_d dx_b/dt(t) + {d²x_b/dt² - G_g x_b}(t+t_d)] / K_p   (docs/handover/models.md §2)
K_p=10.53 s^-2, K_d=3.97 s^-1, t_d=0.155 s, G_g=m_b g/(J_b/l_b+m_b l_b)(被験者の試行平均)。
微分は100 Hz等間隔の中心差分(np.gradient)、t+t_d は線形補間。追加のフィルタ・平滑・オフセット除去はなし(t_d分の末尾は欠損)。"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import cop_movie as m
from overlay import SOURCE, source_file

HERE = Path(__file__).resolve().parent
KP, KD, TD, G = 10.53, 3.97, 0.155, 9.80665
TR = {"suzuki_ta": ("20261221", range(1, 11)), "mori": ("20261222", range(1, 11)),
      "otsubo": ("20261222", range(11, 19)), "seguchi": ("20261222", range(101, 109))}


def gg(s, date, trials):
    out = []
    for t in trials:
        meta = json.loads(source_file(SOURCE / f"{date}_{s}_{m.CONDITION.removeprefix('study_')}_{t:03}", "metadata.json").read_text(encoding="utf-8-sig"))
        M = meta["weight_estimate"]["body_mass_kg"]; h = meta["participant"]["height_cm"] / 100
        mb, lb, jb = .978 * M, .513 * h, .0473 * M * h ** 2
        out.append(mb * G / (jb / lb + mb * lb))
    return float(np.mean(out))


blocks = json.loads(source_file(SOURCE / f"20261222_mori_{m.CONDITION.removeprefix('study_')}_001", "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]["frequency_blocks"]
fig, axes = plt.subplots(2, 4, figsize=(24, 6.5), layout="constrained", sharex=True)
for j, (s, (date, trials)) in enumerate(TR.items()):
    d = pd.read_csv(HERE / f"xb_trials_lpf2hz_{s}.csv"); t = d.time_s.to_numpy(); x = d["mean"].to_numpy() / 1000  # m
    Gg = gg(s, date, trials); dt = t[1] - t[0]
    d1 = np.gradient(x, dt); d2 = np.gradient(d1, dt)
    adv = np.interp(t + TD, t[1:-1], (d2 - Gg * x)[1:-1], left=np.nan, right=np.nan)
    xbar = x + (KD * d1 + adv) / KP
    pd.DataFrame(dict(time_s=t, xb_mean_mm=1000 * x, xbar_b_mean_mm=1000 * xbar)).to_csv(HERE / f"xbar_b_mean_{s}.csv", index=False, float_format="%.5g")
    lim = 1.1 * 1000 * max(np.abs(x).max(), np.nanmax(np.abs(xbar)))
    for i, (y, lab) in enumerate([(1000 * x, r"平均 $x_b$ [mm]"), (1000 * xbar, r"$C_P^{-1}$適用 $\bar{x}_b$ [mm]")]):
        ax = axes[i, j]; ax.plot(t, y, color=m.COL[s], lw=1.6); ax.set_ylim(-lim, lim); ax.set_ylabel(lab, fontsize=9)
        for b in blocks: ax.axvline(b["analysis_interval_s"][0], color="#dce3eb", lw=.6, zorder=0)
        ax.axhline(0, color="#dce3eb", lw=.6); ax.set_xlim(0, t[-1]); ax.spines[["top", "right"]].set_visible(False)
    axes[0, j].set_title(f"{s}（縦軸 ±{lim:.0f} mm, G_g={Gg:.2f}）", color=m.COL[s]); axes[1, j].set_xlabel("時間 [s]")
    print(s, "std xb/xbar mm", round(1000 * x.std(), 2), round(1000 * np.nanstd(xbar), 2))
fig.suptitle(r"平均 $x_b$（上）と $C_P^{-1}$ 適用後の $\bar{x}_b$（下）  $\bar{x}_b=x_b+[K_d\dot{x}_b+\{\ddot{x}_b-G_gx_b\}(t+t_d)]/K_p$", fontsize=12)
plt.rcParams["svg.fonttype"] = "none"
fig.savefig(HERE / "xbar_b_mean.png", dpi=80); fig.savefig(HERE / "xbar_b_mean.svg")
