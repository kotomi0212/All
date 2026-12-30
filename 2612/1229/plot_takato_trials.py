"""takato 12/29 全8試行(実施順 001→008)の COP前後方向・頭部前後加速度の波形を1試行1段で並べる。"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1228"))
import plot_ito_mura_cop_overlay as C
import plot_ito_mura_head_acc_overlay as A
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
FS = 100.0
trials = []
for cname, subs in A.CASES:
    for k, (num, kind) in enumerate(subs["takato"]): trials.append((int(num), cname, k + 1, num, kind))
trials.sort()
COL = {"VRなし": "0.35", "パススルー": "0.35", "head-locked": "#1f5fa8", "world-locked": "#e0301e"}
fig, ax = plt.subplots(len(trials), 2, figsize=(14, 2.1 * len(trials) + 1), sharex=True)
for i, (n, cname, k, num, kind) in enumerate(trials):
    x = C.load("takato", num, kind); raw, lp = A.load("takato", num, kind); t = np.arange(len(x)) / FS
    ax[i, 0].plot(t, x, color=COL[cname], lw=.8); ax[i, 1].plot(t, raw, color=COL[cname], lw=.4, alpha=.3); ax[i, 1].plot(t, lp, color=COL[cname], lw=1)
    ax[i, 0].set_ylabel(f"{n:03d} {cname}\n{k}回目\nCOP [mm]", fontsize=8); ax[i, 1].set_ylabel("加速度 [mm/s²]", fontsize=8)
    ax[i, 0].text(.99, .92, f"SD {x.std():.1f} mm", transform=ax[i, 0].transAxes, ha="right", va="top", fontsize=8)
    ax[i, 1].text(.99, .92, f"SD {raw.std():.0f}", transform=ax[i, 1].transAxes, ha="right", va="top", fontsize=8)
    print(f"{n:03d} {cname} {k}回目: COP SD {x.std():.1f} mm (線形トレンド後 {np.std(x-np.polyval(np.polyfit(t,x,1),t)):.1f}), 加速度 SD {raw.std():.0f}, 前半/後半平均差 {raw[:5000].mean()-raw[5000:].mean():.0f}")
    for a in ax[i]: a.grid(alpha=.3); a.tick_params(labelsize=8)
ax[0, 0].set_title("COP前後方向", fontsize=11); ax[0, 1].set_title("頭部前後加速度(生(薄)+10 Hz LP)", fontsize=11)
for a in ax[-1]: a.set_xlabel("時間 [s]")
fig.suptitle("takato 12/29 試行別波形(実施順 001→008)", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, .98))
fig.savefig(HERE / "takato_trials_waves.png", dpi=110); fig.savefig(HERE / "takato_trials_waves.svg", format="svg")
