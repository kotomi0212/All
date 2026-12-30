"""COPのみ: 空間固定/頭部固定 の振幅比を周波数の関数で、1回目・2回目を分けて併記(平均しない)。
各ペア(同じ回目の頭部固定と空間固定)で、1/3オクターブ幅スライディング帯域RMSの比。"""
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
FS = 100.0; COLS = (C.C1, C.C2); SUBJ = {"mura29": "被験者1(mura)", "takato": "takato"}
def amp(x):
    t = np.arange(len(x)) / FS; x = x - np.polyval(np.polyfit(t, x, 1), t); w = np.hanning(len(x))
    return np.fft.rfftfreq(len(x), 1 / FS), np.abs(np.fft.rfft(x * w)) * 2 / w.sum()
def band_rms(f, a, centers, frac=1 / 3):
    lo, hi = centers * 2 ** (-frac / 2), centers * 2 ** (frac / 2)
    return np.array([np.sqrt(np.mean(a[(f >= l) & (f <= h)] ** 2)) if ((f >= l) & (f <= h)).any() else np.nan for l, h in zip(lo, hi)])
cen = np.geomspace(0.05, 1.0, 150)
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
for j, (s, lab) in enumerate(SUBJ.items()):
    a = ax[j]
    for k in range(2):
        xh = C.load(s, *A.CASES[2][1][s][k]); xw = C.load(s, *A.CASES[3][1][s][k])
        fh, ah = amp(xh); fw, aw = amp(xw)
        ratio = band_rms(fw, aw, cen) / band_rms(fh, ah, cen)
        a.plot(cen, ratio, color=COLS[k], ls=":", lw=2.5, label=f"{k+1}回目 振幅比(空間固定/頭部固定)")
        m = (cen >= .1) & (cen <= .2); print(f"{lab} {k+1}回目: 0.1-0.2Hz 平均比 {np.nanmean(ratio[m]):.2f}, 最小 {np.nanmin(ratio):.2f} @ {cen[np.nanargmin(ratio)]:.2f} Hz")
    a.axhline(1, color="0.5", lw=1); a.set_yscale("log"); a.set_xlim(0, 1.0); a.grid(alpha=.3, which="both")
    a.set_xlabel("周波数 [Hz]"); a.set_ylabel("COP前後方向 振幅比(空間固定/頭部固定)[倍]"); a.set_title(lab, fontsize=12)
    a.legend(fontsize=8, loc="upper right")
fig.suptitle("12/29 点群壁 COP ゲイン変化 頭部固定→空間固定(試行別, 1/3オクターブ帯域RMSの比; <1 で空間固定が小さい)", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(HERE / "gain_ratio_cop_trials.png", dpi=130); fig.savefig(HERE / "gain_ratio_cop_trials.svg", format="svg")
