"""12/29 点群壁: 帯域(0.1-0.5 Hz)パワーの時間変化。20 s窓を10 sずつずらす。head-locked(青) vs world-locked(赤)、実線=1回目/破線=2回目。
IMUの段差(mura 004, takato 005/007/008)は除去+水準合わせ後、元の時刻軸で窓に入れる(除去区間が窓の1割超なら欠測)。"""
import sys
from pathlib import Path
import numpy as np
from scipy.signal import welch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1228"))
import plot_ito_mura_cop_overlay as C
import plot_ito_mura_head_acc_overlay as A
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
FS = 100.0; WIN, HOP = 20.0, 10.0; BAND = (0.1, 0.5)
STEPS = {("mura29", "004"): [61.2], ("takato", "005"): [30.6, 51.7], ("takato", "008"): [14.2, 76.2], ("takato", "007"): [40.9]}
SUBJ = {"mura29": "被験者1(mura)", "takato": "takato"}
def stitch_t(x, steps, pre=.5, gap=3.0):
    keep = np.ones(len(x), bool); cuts = sorted(steps)
    for t in cuts: keep[int((t - pre) * FS):int((t + gap) * FS)] = False
    idx = np.nonzero(keep)[0]; seg = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
    out = x[seg[0]].copy(); outs = [out]
    for sg in seg[1:]:
        v = x[sg] - x[sg][:500].mean() + outs[-1][-500:].mean(); outs.append(v)
    return np.concatenate(outs), idx / FS
def tc(x, t):
    cs, ps = [], []
    for t0 in np.arange(0, 100 - WIN + 1e-9, HOP):
        m = (t >= t0) & (t < t0 + WIN)
        if m.sum() < .9 * WIN * FS: cs.append(t0 + WIN / 2); ps.append(np.nan); continue
        y = x[m]; f, p = welch(y, FS, window="hann", nperseg=len(y), detrend="linear"); k = (f >= BAND[0]) & (f <= BAND[1])
        cs.append(t0 + WIN / 2); ps.append(p[k].mean())
    return np.array(cs), np.array(ps)
fig, ax = plt.subplots(2, 2, figsize=(13, 8))
for j, (s, lab) in enumerate(SUBJ.items()):
    for ci, (cname, col) in ((2, ("head-locked", "#1f5fa8")), (3, ("world-locked", "#e0301e"))):
        for k, (num, kind) in enumerate(A.CASES[ci][1][s]):
            ls = "-" if k == 0 else "--"
            x = C.load(s, num, kind); t = np.arange(len(x)) / FS
            c, p = tc(x, t); ax[0, j].plot(c, p, color=col, ls=ls, marker="o", ms=3, lw=1.2, label=f"{cname} {k+1}回目")
            raw, _ = A.load(s, num, kind); tt = np.arange(len(raw)) / FS
            if (s, num) in STEPS: raw, tt = stitch_t(raw, STEPS[(s, num)])
            c, p = tc(raw, tt); ax[1, j].plot(c, p, color=col, ls=ls, marker="o", ms=3, lw=1.2, label=f"{cname} {k+1}回目")
    for r, yl in enumerate(("COP前後方向 0.1–0.5 Hz パワー [mm²/Hz]", "頭部前後加速度 0.1–0.5 Hz パワー [(mm/s²)²/Hz]")):
        a = ax[r, j]; a.set_yscale("log"); a.grid(alpha=.3, which="both"); a.set_xlabel("窓の中心時刻 [s](20 s窓, 10 s刻み)"); a.set_ylabel(yl, fontsize=9); a.set_xlim(0, 100); a.legend(fontsize=8, ncol=2)
    ax[0, j].set_title(lab, fontsize=12)
fig.suptitle("12/29 点群壁: 帯域パワーの時間変化(青=頭部固定, 赤=空間固定, 実線=1回目, 破線=2回目)", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig(HERE / "band_power_timecourse.png", dpi=130); fig.savefig(HERE / "band_power_timecourse.svg", format="svg")
