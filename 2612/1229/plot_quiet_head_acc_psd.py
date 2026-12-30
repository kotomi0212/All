"""静止立位の頭部前後加速度(external_imu_count_2)のPSDを被験者ごとに試行重ね描き。
1228のVRなし(ito 111/113, mura 001/008)は頭部IMU未装着のため除外。0〜0.5 Hzと1 Hz付近のピーク再現性を見る。"""
import sys, itertools
from pathlib import Path
import numpy as np
from scipy.signal import welch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1228"))
import plot_ito_mura_head_acc_overlay as A
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
FS = 100.0
SUBJ = [("ito 12/28", "ito", [("112", "パススルー"), ("114", "パススルー")]),
        ("被験者1 12/28", "mura", [("002", "パススルー"), ("007", "パススルー")]),
        ("被験者1 12/29", "mura29", [("005", "VRなし"), ("006", "VRなし")]),
        ("takato 12/29", "takato", [("001", "VRなし"), ("002", "VRなし"), ("003", "パススルー"), ("004", "パススルー")])]
COL = {"VRなし": "#1f5fa8", "パススルー": "#e0301e"}; LS = ["-", "--"]
def psd(x):
    return welch(x, FS, nperseg=int(40 * FS), noverlap=int(30 * FS), detrend="linear")
def top(f, p, lo, hi, n=3):
    s = np.where((f >= lo) & (f <= hi))[0]
    loc = sorted([i for i in s if p[i] > p[i-1] and p[i] > p[i+1]], key=lambda i: -p[i])[:n]
    return [round(float(f[i]), 3) for i in loc]
if __name__ == "__main__":
    fig, ax = plt.subplots(2, 4, figsize=(19, 8)); R = {}
    for j, (label, key, trials) in enumerate(SUBJ):
        cnt = {}
        for num, cond in trials:
            k = cnt.get(cond, 0); cnt[cond] = k + 1
            raw, _ = A.load(key, num, "force_only"); f, p = psd(raw)
            kw = dict(color=COL[cond], ls=LS[k], lw=1.3, alpha=.9, label=f"{cond}{k+1} ({num})")
            ax[0, j].loglog(f[1:], p[1:], **kw); ax[1, j].semilogy(f, p, **kw)
            R[(key, num)] = (f, p)
            print(f"{label} {cond}{k+1}({num}): 0.05-0.5 Hz {top(f,p,.05,.5)} / 0.5-2 Hz {top(f,p,.5,2,2)}")
        ax[0, j].axvspan(0.02, 0.5, color="#ddd", alpha=.4); ax[1, j].axvspan(0, 0.5, color="#ddd", alpha=.4)
        ax[0, j].set_xlim(0.02, 5); ax[1, j].set_xlim(0, 3); ax[0, j].set_title(label, fontsize=13)
        ax[0, j].legend(fontsize=8)
        for r in range(2): ax[r, j].grid(alpha=.3, which="both"); ax[r, j].set_xlabel("周波数 [Hz]")
    ax[0, 0].set_ylabel("頭部前後加速度 PSD [(mm/s²)²/Hz]\n(両対数, 灰=0〜0.5 Hz)"); ax[1, 0].set_ylabel("PSD (片対数 0〜3 Hz)")
    fig.suptitle("静止立位 頭部前後加速度のパワースペクトル(Welch 40 s窓)", fontsize=14)
    fig.tight_layout(); fig.savefig(HERE / "quiet_head_acc_psd.png", dpi=130)
    # 再現性: 個人内 vs 個人間, 帯域別(傾向除去後の残差相関)
    def resid(f, p, lo, hi):
        s = (f >= lo) & (f <= hi); lf, lp = np.log10(f[s]), np.log10(p[s])
        return lp - np.polyval(np.polyfit(lf, lp, 1), lf)
    who = lambda k: {"mura29": "mura"}.get(k, k)
    for lo, hi in ((0.05, 0.5), (0.5, 2.0)):
        w, b = [], []
        for (a, fa), (c, fc) in itertools.combinations(R.items(), 2):
            r = np.corrcoef(resid(*fa, lo, hi), resid(*fc, lo, hi))[0, 1]
            (w if who(a[0]) == who(c[0]) else b).append(r)
        print(f"{lo}-{hi} Hz 残差相関 個人内 n={len(w)} 平均{np.mean(w):+.2f} / 個人間 n={len(b)} 平均{np.mean(b):+.2f}")
