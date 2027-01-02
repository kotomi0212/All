import matplotlib; matplotlib.rcParams["svg.fonttype"] = "none"
"""実験1 代表試行(映像固定006, 空間固定004): COP前後の生波形に0.05 Hz以下のドリフト成分を重ね、除去後の波形を並べる。
ドリフト = 4次バターワース低域通過(遮断0.05 Hz, 零位相 sosfiltfilt)。除去後 = 生波形 − ドリフト。"""
import sys
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; ALL = HERE.parents[1]
sys.path.insert(0, str(ALL / "2612/1228"))
import plot_ito_mura_cop_overlay as C
C.DATE["kishi"] = "20261230"
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
FS = 100.0; SOS = butter(4, .05, btype="low", fs=FS, output="sos")
cases = (("映像固定", "006", "dots_head_locked", "tab:blue"), ("空間固定", "004", "dots_world_locked", "tab:green"))
fig, ax = plt.subplots(2, 2, figsize=(14, 7), sharex=True, sharey=True)
for r, (lab, n, k, c) in enumerate(cases):
    x = C.load("kishi", n, k); x = x - x.mean(); t = np.arange(len(x)) / FS
    d = sosfiltfilt(SOS, x); y = x - d
    ax[r, 0].plot(t, x, c=c, lw=.9, label="生波形(オフセット除去)"); ax[r, 0].plot(t, d, c="tab:red", lw=2, label="ドリフト(0.05 Hz以下)")
    ax[r, 1].plot(t, y, c=c, lw=.9); ax[r, 1].axhline(0, c="gray", lw=.5)
    ax[r, 0].set_title(f"{lab} 試行{n}: 生波形 + ドリフト(SD {d.std():.2f} mm)", fontsize=10)
    ax[r, 1].set_title(f"{lab} 試行{n}: ドリフト除去後(SD {y.std():.2f} mm; 生波形 SD {x.std():.2f} mm)", fontsize=10)
    ax[r, 0].legend(fontsize=8, loc="upper right"); ax[r, 0].set_ylabel("COP前後 [mm]")
    print(lab, n, "SD 生 %.2f / ドリフト %.2f / 除去後 %.2f mm; p-p 生 %.1f → 除去後 %.1f mm" % (x.std(), d.std(), y.std(), np.ptp(x), np.ptp(y)))
for a in ax.ravel(): a.grid(alpha=.3)
ax[1, 0].set_xlabel("時間 [s]"); ax[1, 1].set_xlabel("時間 [s]")
fig.suptitle("実験1 kishi 12/30 点群壁: 代表試行のCOP前後方向 ドリフト(0.05 Hz以下)の除去", fontsize=11)
plt.tight_layout(); plt.savefig(HERE / "exp1_drift.png", dpi=140); plt.savefig(HERE / "exp1_drift.svg", format="svg")
