"""頭部前後加速度(全条件・全試行, 0〜5 Hz)で、多くの試行に共通するピークがあるかを可視化。
上段: 被験者ごとに全試行のスペクトル(100 s FFT, 平均除去+線形トレンド除去, 0.05 Hz移動平均)を重ね描き(条件で色分け)。
下段: 各試行で「周囲(±0.5 Hz)の中央値の3倍以上」の局所ピークを検出し、周波数ビンごとに何%の試行でピークが出たかを棒表示。
ito/muraの12/28 VRなしは頭部IMU未装着のため除外。"""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter1d, median_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1228"))
import plot_ito_mura_head_acc_overlay as A
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
FS = 100.0; FMAX = 5.0
CC = {"VRなし": "#555555", "パススルー": "#2a8a4a", "head-locked": "#d9650b", "world-locked": "#1f5fa8"}
GROUPS = [("ito", ["ito"]), ("被験者1(mura)", ["mura", "mura29"]), ("takato", ["takato"])]

def trials_of(keys):
    out = []
    for cname, subs in A.CASES:
        for k in keys:
            if cname == "VRなし" and k in ("ito", "mura"): continue
            for num, kind in subs[k]: out.append((k, num, kind, cname))
    return out

def smooth_spec(x):
    f, a = A.spec(x); s = f <= FMAX
    p = uniform_filter1d(a ** 2, size=5)          # 0.05 Hz 移動平均(パワー)
    return f[s], p[s]

def peak_bins(f, p):
    bg = median_filter(p, size=101, mode="nearest")   # ±0.5 Hz の中央値
    ok = (p > 3 * bg) & (p >= np.roll(p, 1)) & (p >= np.roll(p, -1)) & (f > 0.3)
    return f[ok]

if __name__ == "__main__":
    fig, ax = plt.subplots(2, 3, figsize=(19, 9), gridspec_kw=dict(height_ratios=[3, 1.6]))
    edges = np.arange(0, FMAX + 0.1, 0.1)
    for j, (title, keys) in enumerate(GROUPS):
        T = trials_of(keys); H = np.zeros(len(edges) - 1)
        for k, num, kind, cname in T:
            raw, _ = A.load(k, num, kind); f, p = smooth_spec(raw)
            ax[0, j].semilogy(f, p, color=CC[cname], lw=.8, alpha=.55)
            H += np.histogram(peak_bins(f, p), bins=edges)[0] > 0
        H = H / len(T) * 100
        ax[1, j].bar(edges[:-1], H, width=0.1, align="edge", color="#444")
        top = np.argsort(-H)[:4]
        print(f"{title}: n={len(T)}試行  ピーク出現率の上位 " + ", ".join(f"{edges[i]:.1f}-{edges[i]+.1:.1f}Hz {H[i]:.0f}%" for i in sorted(top)))
        ax[0, j].set_title(f"{title}  (n={len(T)}試行)", fontsize=13); ax[0, j].set_xlim(0, FMAX); ax[1, j].set_xlim(0, FMAX)
        ax[1, j].set_xlabel("周波数 [Hz]"); ax[0, j].grid(alpha=.3, which="both"); ax[1, j].grid(alpha=.3)
        ax[1, j].set_ylim(0, 100)
    for c, col in CC.items(): ax[0, 0].plot([], [], color=col, label=c)
    ax[0, 0].legend(fontsize=9, loc="upper right")
    ax[0, 0].set_ylabel("頭部前後加速度 パワー [(mm/s²)²]"); ax[1, 0].set_ylabel("ピークが出た試行の割合 [%]\n(0.1 Hzビン)")
    fig.suptitle("頭部前後加速度スペクトル 0〜5 Hz: 全試行の重ね描きと、試行間で共通するピークの出現率", fontsize=14)
    fig.tight_layout(); fig.savefig(HERE / "head_acc_common_peaks.png", dpi=130)
