"""12/29 mura・takato: 頭部固定 > 空間固定 となる周波数帯の検定(周波数ごと)。
各試行を20 sの非重複セグメントに分割(Hann, 線形トレンド除去, 0.04 Hz HP後)→Welchパワー(分解能0.05 Hz)。
各ペア(mura1/2回目, takato1/2回目)で、周波数ごとにパワー比 P頭部/P空間 のF検定(片側, 自由度 2K_h, 2K_w)。
4ペアはFisher法で統合 → 周波数方向(0.05-0.5 Hz)でBH-FDR。IMUの段差は除去+水準合わせ(段差前後連結)。"""
import sys
from pathlib import Path
import numpy as np
from scipy import stats
from scipy.signal import welch, butter, sosfiltfilt
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1228"))
import plot_ito_mura_cop_overlay as C
import plot_ito_mura_head_acc_overlay as A
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
FS = 100.0; NPS = 2000; FMAX = 0.5; HP = butter(4, 0.04, "highpass", fs=FS, output="sos")
STEPS = {("mura29", "004"): [61.2], ("takato", "005"): [30.6, 51.7], ("takato", "008"): [14.2, 76.2], ("takato", "007"): [40.9]}
SUBJ = {"mura29": ("被験者1(mura)", "#1f5fa8"), "takato": ("takato", "#e0701e")}
def stitch_x(x, steps, pre=.5, gap=3.0):
    keep = np.ones(len(x), bool)
    for t in steps: keep[int((t - pre) * FS):int((t + gap) * FS)] = False
    idx = np.nonzero(keep)[0]; seg = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1); outs = [x[seg[0]]]
    for sg in seg[1:]: outs.append(x[sg] - x[sg][:500].mean() + outs[-1][-500:].mean())
    return np.concatenate(outs)
def seg_psd(x):
    x = sosfiltfilt(HP, x); f, p = welch(x, FS, window="hann", nperseg=NPS, noverlap=0, detrend="linear")
    return f, p, len(x) // NPS
def bh(p):
    o = np.argsort(p); q = np.empty_like(p); m = len(p); r = p[o] * m / (np.arange(m) + 1)
    q[o] = np.minimum.accumulate(r[::-1])[::-1].clip(max=1); return q
res = {}
for r, nm in enumerate(("COP", "IMU")):
    pairs = []
    for s in SUBJ:
        for k in range(2):
            P = []
            for ci in (2, 3):
                num, kind = A.CASES[ci][1][s][k]
                if r == 0: x = C.load(s, num, kind)
                else:
                    x, _ = A.load(s, num, kind)
                    if (s, num) in STEPS: x = stitch_x(x, STEPS[(s, num)])
                P.append(seg_psd(x))
            f = P[0][0]; m = (f > 0) & (f <= FMAX + 1e-9); ratio = P[0][1][m] / P[1][1][m]
            pv = stats.f.sf(ratio, 2 * P[0][2], 2 * P[1][2]); pairs.append((s, k, ratio, pv, P[0][2], P[1][2]))
    fr = f[m]; pv = np.array([p[3] for p in pairs]); chi = -2 * np.log(np.clip(pv, 1e-300, 1)).sum(0); pc = stats.chi2.sf(chi, 2 * len(pairs)); q = bh(pc)
    res[nm] = (fr, pairs, pc, q)
    print(nm, "セグメント数(頭,空)", [(p[4], p[5]) for p in pairs])
    for i, fq in enumerate(fr): print(f"  {fq:.2f} Hz  比(幾何平均) {np.exp(np.mean([np.log(p[2][i]) for p in pairs])):.2f}  各ペアp {np.round(pv[:, i], 3)}  Fisher p {pc[i]:.4f}  FDR q {q[i]:.3f}")
fig, ax = plt.subplots(2, 1, figsize=(10, 8.5), sharex=True)
for r, nm in enumerate(("COP", "IMU")):
    fr, pairs, pc, q = res[nm]; a = ax[r]
    for s, k, ratio, pv, _, _ in pairs:
        lab, col = SUBJ[s]; a.plot(fr, ratio, color=col, ls="-" if k == 0 else "--", lw=1, alpha=.8, label=f"{lab} {k+1}回目")
        sig = pv < .05; a.plot(fr[sig], ratio[sig], "o", color=col, ms=6, mfc=col); a.plot(fr[~sig], ratio[~sig], "o", color=col, ms=4, mfc="white")
    gm = np.exp(np.mean([np.log(p[2]) for p in pairs], axis=0)); a.plot(fr, gm, color="k", lw=2.2, label="4ペアの幾何平均")
    for fq, qq in zip(fr, q):
        if qq < .05: a.axvspan(fq - .025, fq + .025, color="g", alpha=.2)
    a.axhline(1, color="k", lw=.8); a.set_yscale("log"); a.grid(alpha=.3, which="both"); a.set_xlim(0, FMAX + .03)
    a.set_ylabel(f"{nm}  パワー比 P頭部固定 / P空間固定"); a.legend(fontsize=8, ncol=3, loc="upper right")
ax[1].set_xlabel("周波数 [Hz] (0.05 Hz刻み)")
fig.suptitle("12/29 頭部固定 vs 空間固定: 周波数ごとのパワー比(1超=頭部固定が大)\n塗りつぶし丸=そのペア単独でp<0.05(片側F検定), 緑帯=4ペア統合(Fisher)でFDR q<0.05", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, .94)); fig.savefig(HERE / "head_gt_world_by_freq.png", dpi=130); fig.savefig(HERE / "head_gt_world_by_freq.svg", format="svg")
