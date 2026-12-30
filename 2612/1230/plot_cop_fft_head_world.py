"""12/29 mura・takato の COP前後方向FFT: 左=頭部固定、右=空間固定。行=被験者×(1回目/2回目)。0-0.5 Hz。"""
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
SUBJ = [("mura29", "被験者1(mura)"), ("takato", "takato")]; COLS = (C.C1, C.C2)
fig, ax = plt.subplots(4, 2, figsize=(11, 11), sharex=True, sharey=True)
tops = []
for i, (s, lab) in enumerate(SUBJ):
    for k in range(2):
        for j, ci in enumerate((2, 3)):
            num, kind = A.CASES[ci][1][s][k]; x = C.load(s, num, kind)
            w = np.hanning(len(x)); f = np.fft.rfftfreq(len(x), .01); sp = np.abs(np.fft.rfft(x * w)) * 2 / w.sum()
            a = ax[2 * i + k, j]; a.plot(f, sp, color=COLS[k], lw=1.2); tops.append(sp[f <= .5].max())
            a.text(.98, .93, f"{lab} {k+1}回目", transform=a.transAxes, ha="right", va="top", fontsize=9, color=COLS[k]); a.grid(alpha=.3)
for a in ax.flat: a.set_xlim(0, .5); a.set_ylim(0, max(tops) * 1.08)
ax[0, 0].set_title("head-locked(頭部固定)", fontsize=12); ax[0, 1].set_title("world-locked(空間固定)", fontsize=12)
for a in ax[-1]: a.set_xlabel("周波数 [Hz]")
for r in range(4): ax[r, 0].set_ylabel("COP前後方向 FFT振幅 [mm]", fontsize=9)
fig.suptitle("12/29 点群壁 COP前後方向 FFT(0〜0.5 Hz)", fontsize=13); fig.tight_layout(rect=(0, 0, 1, .97))
fig.savefig(HERE / "cop_fft_head_world.png", dpi=130); fig.savefig(HERE / "cop_fft_head_world.svg", format="svg")
