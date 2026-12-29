"""12/29(点群壁) FFT振幅の比 = 空間固定(world-locked) / 頭部固定(head-locked)。1回目÷1回目、2回目÷2回目。0-0.5 Hz。
mura world-locked 2回目(004)のIMUは段差前後連結済み。"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1228")); sys.path.insert(0, str(HERE))
import plot_ito_mura_cop_overlay as C
import plot_ito_mura_head_acc_overlay as A
from plot_head_vs_world_fft import stitch, spec, SUBJ
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
fig, ax = plt.subplots(2, 1, figsize=(9, 8))
for s, (lab, col) in SUBJ.items():
    head, world = A.CASES[2][1][s], A.CASES[3][1][s]
    for k in range(2):
        ls = "-" if k == 0 else "--"
        for r in range(2):
            sp = []
            for num, kind in (head[k], world[k]):
                if r == 0: x = C.load(s, num, kind)
                else:
                    x, _ = A.load(s, num, kind)
                    if s == "mura29" and num == "004": x, _ = stitch(x)
                f, a = spec(x); sp.append((f, a))
            fh, ah = sp[0]; fw, aw = sp[1]; m = (fh > 0) & (fh <= .5)   # 長さが違う場合(段差連結)は周波数格子を頭部固定側に補間
            ax[r].plot(fh[m], np.interp(fh[m], fw, aw) / ah[m], color=col, ls=ls, lw=1.2, label=f"{lab} {k+1}回目")
for r, yl in enumerate(("COP前後方向", "頭部前後加速度")):
    a = ax[r]; a.axhline(1, color="k", lw=.8); a.set_yscale("log"); a.set_xlim(0, .5); a.grid(alpha=.3, which="both")
    a.set_xlabel("周波数 [Hz]"); a.set_ylabel(f"{yl} FFT振幅比\n(空間固定 ÷ 頭部固定)"); a.legend(fontsize=8, ncol=2)
fig.suptitle("12/29 点群壁: 空間固定 ÷ 頭部固定 のFFT振幅比 (1回目÷1回目, 2回目÷2回目)", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, .97))
fig.savefig(HERE / "world_over_head_ratio.png", dpi=130); fig.savefig(HERE / "world_over_head_ratio.svg", format="svg")
