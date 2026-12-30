"""静止立位(force_only: VRなし/パススルー, 各100 s)のCOP前後方向パワースペクトルを被験者ごとに試行重ね描き。
0〜0.5 Hz(両対数)にピークが試行間で再現するか、0〜2 Hz(片対数)で1 Hz付近の再現ピークとの対比を見る。
被験者: ito / 被験者1(mura: 12/28と12/29) / takato。seguchi本人は対象外。"""
import sys
from pathlib import Path
import numpy as np
from scipy.signal import welch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1228"))
import plot_ito_mura_cop_overlay as C

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
FS = 100.0
# (表示名, subjキー, [(番号, 条件)])
SUBJ = [("ito", "ito", [("111", "VRなし"), ("113", "VRなし"), ("112", "パススルー"), ("114", "パススルー")]),
        ("被験者1 12/28", "mura", [("001", "VRなし"), ("008", "VRなし"), ("002", "パススルー"), ("007", "パススルー")]),
        ("被験者1 12/29", "mura29", [("005", "VRなし"), ("006", "VRなし")]),
        ("takato", "takato", [("001", "VRなし"), ("002", "VRなし"), ("003", "パススルー"), ("004", "パススルー")])]
COL = {"VRなし": "#1f5fa8", "パススルー": "#e0301e"}
LS = ["-", "--"]

def psd(x):
    return welch(x, FS, nperseg=int(40 * FS), noverlap=int(30 * FS), detrend="linear")

def peaks(f, p, lo=0.05, hi=0.5, n=3):
    """帯域内の局所極大のうち上位n個の周波数"""
    s = np.where((f >= lo) & (f <= hi))[0]
    loc = [i for i in s if p[i] > p[i - 1] and p[i] > p[i + 1]]
    loc = sorted(loc, key=lambda i: -p[i])[:n]
    return [round(float(f[i]), 3) for i in loc]

if __name__ == "__main__":
    fig, ax = plt.subplots(2, 4, figsize=(19, 8))
    for j, (label, key, trials) in enumerate(SUBJ):
        cnt = {}
        for num, cond in trials:
            k = cnt.get(cond, 0); cnt[cond] = k + 1
            x = C.load(key, num, "force_only")
            f, p = psd(x)
            kw = dict(color=COL[cond], ls=LS[k], lw=1.3, alpha=.9, label=f"{cond}{k+1} ({num})")
            ax[0, j].loglog(f[1:], p[1:], **kw)
            ax[1, j].semilogy(f, p, **kw)
            print(f"{label} {cond}{k+1}({num}): 0.05-0.5 Hz上位ピーク {peaks(f, p)}  / 0.5-2 Hz最大 {f[(f>=.5)&(f<=2)][np.argmax(p[(f>=.5)&(f<=2)])]:.2f} Hz")
        ax[0, j].set_xlim(0.02, 2); ax[0, j].axvspan(0.02, 0.5, color="#dddddd", alpha=.4)
        ax[0, j].set_title(label, fontsize=13); ax[1, j].set_xlim(0, 2)
        ax[1, j].axvspan(0, 0.5, color="#dddddd", alpha=.4)
        ax[0, j].legend(fontsize=8); ax[1, j].set_xlabel("周波数 [Hz]"); ax[0, j].set_xlabel("周波数 [Hz]")
        for r in range(2): ax[r, j].grid(alpha=.3, which="both")
    ax[0, 0].set_ylabel("COP前後 PSD [mm²/Hz]\n(両対数, 灰=0〜0.5 Hz)"); ax[1, 0].set_ylabel("COP前後 PSD [mm²/Hz]\n(片対数 0〜2 Hz)")
    fig.suptitle("静止立位 COP前後のパワースペクトル(Welch 40 s窓, 100 s試行) 低周波帯に試行間で再現するピークはあるか", fontsize=14)
    fig.tight_layout(); fig.savefig(HERE / "quiet_psd_low_band.png", dpi=130)
