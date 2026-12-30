"""空間固定/頭部固定 の振幅比(ゲイン変化)を周波数の関数で。12/29 点群壁, 被験者ごと, COP(上)・頭部IMU(下)。
FFT: 1回目・2回目の振幅スペクトルを平均(ハニング, 100 s)。比: 1/3オクターブ幅のスライディング帯域RMSの比(空間固定/頭部固定)。
薄青点線=頭部固定のFFT(1・2回目平均, 右軸)。IMUの段差は除去+水準合わせ(段差前後連結)。"""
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
STEPS = {("mura29", "004"): [61.2], ("takato", "005"): [30.6, 51.7], ("takato", "008"): [14.2, 76.2], ("takato", "007"): [40.9]}
SUBJ = {"mura29": "被験者1(mura)", "takato": "takato"}
def stitch_x(x, steps, pre=.5, gap=3.0):
    keep = np.ones(len(x), bool)
    for t in steps: keep[int((t - pre) * FS):int((t + gap) * FS)] = False
    idx = np.nonzero(keep)[0]; seg = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1); outs = [x[seg[0]]]
    for sg in seg[1:]: outs.append(x[sg] - x[sg][:500].mean() + outs[-1][-500:].mean())
    return np.concatenate(outs)
def amp(x):
    t = np.arange(len(x)) / FS; x = x - np.polyval(np.polyfit(t, x, 1), t); w = np.hanning(len(x))
    return np.fft.rfftfreq(len(x), 1 / FS), np.abs(np.fft.rfft(x * w)) * 2 / w.sum()
def band_rms(f, a, centers, frac=1 / 3):
    lo, hi = centers * 2 ** (-frac / 2), centers * 2 ** (frac / 2)
    return np.array([np.sqrt(np.mean(a[(f >= l) & (f <= h)] ** 2)) if ((f >= l) & (f <= h)).any() else np.nan for l, h in zip(lo, hi)])
cen = np.geomspace(0.05, 1.0, 120)
fig, ax = plt.subplots(2, 2, figsize=(14, 8), sharex=True); TW = [[None, None], [None, None]]
for j, (s, lab) in enumerate(SUBJ.items()):
    for r, nm in enumerate(("COP前後方向", "頭部前後加速度")):
        spec = {}
        for ci, cn in ((2, "head"), (3, "world")):
            acc = []
            for k, (num, kind) in enumerate(A.CASES[ci][1][s]):
                if r == 0: x = C.load(s, num, kind)
                else:
                    x, _ = A.load(s, num, kind)
                    if (s, num) in STEPS: x = stitch_x(x, STEPS[(s, num)])
                f, a = amp(x); acc.append(np.interp(np.geomspace(0.02, 1.0, 600), f, a))
            spec[cn] = np.mean(acc, axis=0)
        fg = np.geomspace(0.02, 1.0, 600)
        ratio = band_rms(fg, spec["world"], cen) / band_rms(fg, spec["head"], cen)
        a = ax[r, j]; a.plot(cen, ratio, color="g", ls=":", lw=2.5); a.axhline(1, color="0.5", lw=1)
        a.set_xlim(0, 1.0); a.set_ylabel(f"{nm} 振幅比(空間固定/頭部固定)[倍]"); a.grid(alpha=.3, which="both")
        b = a.twinx(); b.plot(fg, spec["head"], color="#6fa8dc", ls=":", lw=1); b.set_ylabel("頭部固定 FFT振幅(1・2回目平均)", fontsize=8); b.set_ylim(bottom=0); TW[r][j] = b
        a.set_zorder(b.get_zorder() + 1); a.patch.set_visible(False)
        k = np.nanargmin(ratio); print(f"{lab} {nm}: 最小 {ratio[k]:.2f} 倍 @ {cen[k]:.2f} Hz; 0.1-0.2Hz 平均 {np.nanmean(ratio[(cen >= .1) & (cen <= .2)]):.2f}")
    ax[0, j].set_title(lab, fontsize=12); ax[1, j].set_xlabel("周波数 [Hz]")
YL = (0, 3.5)
for r in range(2):
    top = max(t.get_ylim()[1] for t in TW[r])
    for j in range(2): ax[r, j].set_ylim(*YL); TW[r][j].set_ylim(0, top)
fig.suptitle("12/29 点群壁 ゲイン変化 頭部固定→空間固定 (1・2回目平均FFT, 1/3オクターブ帯域RMSの比; <1 で空間固定が小さい)", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(HERE / "gain_ratio_space_over_head.png", dpi=130); fig.savefig(HERE / "gain_ratio_space_over_head.svg", format="svg")
