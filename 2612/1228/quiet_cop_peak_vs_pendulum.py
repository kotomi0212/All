"""静止立位(force_only, VRなし/パススルー各2回)のCOP前後方向スペクトルのピーク・代表周波数を、
倒立振子の固有振動数(√(mgl/I))および文献値の帯域と並べる。
パワースペクトル(Welch, 25 s窓)でピークを取る。最低域(<0.1 Hz)のドリフトは除外。"""
import sys
import numpy as np
from scipy.signal import welch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from plot_ito_mura_cop_overlay import load, FS, OUT

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
# 被験者: (表示名, 試行[(番号, ラベル)], 身長m, 体重kg)
SUBJ = {"ito": ("ito", [("111", "VRなし1"), ("113", "VRなし2"), ("112", "パススルー1"), ("114", "パススルー2")], 1.70, 66.468),
        "mura": ("被験者1", [("001", "VRなし1"), ("008", "VRなし2"), ("002", "パススルー1"), ("007", "パススルー2")], 1.80, 66.624)}
G = 9.80665

def f_pendulum(H, m):
    l = (0.55 - 0.039) * H
    return [np.sqrt(m * G * l / I) / (2 * np.pi) for I in (m * l ** 2, m * (2 * l) ** 2 / 3)]

def band_stats(f, p, lo=0.1, hi=2.0):
    s = (f >= lo) & (f <= hi); ff, pp = f[s], p[s]
    c = np.cumsum(pp) / pp.sum()
    return ff[np.argmax(pp)], ff[np.searchsorted(c, 0.5)], (ff * pp).sum() / pp.sum()

if __name__ == "__main__":
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for a, (s, (name, trials, H, m)) in zip(ax, SUBJ.items()):
        lo, hi = f_pendulum(H, m)
        a.axvspan(0.3, 0.5, color="#bbbbbb", alpha=.35, label="文献目安 0.3〜0.5 Hz")
        a.axvspan(min(lo, hi), max(lo, hi), color="#e0301e", alpha=.25, label=f"倒立振子 {min(lo,hi):.2f}〜{max(lo,hi):.2f} Hz")
        pk = []
        for num, lab in trials:
            x = load(s, num, "force_only")
            f, p = welch(x, FS, nperseg=int(25 * FS), noverlap=int(12.5 * FS), detrend="linear")
            a.semilogy(f, p, lw=1, alpha=.8, label=f"{lab}")
            fp, fm, fc = band_stats(f, p); pk.append((lab, fp, fm, fc))
            print(f"{name} {lab}({num}): ピーク {fp:.2f} Hz / 中央周波数 {fm:.2f} Hz / 平均周波数 {fc:.2f} Hz")
        print(f"{name}: 倒立振子 {min(lo,hi):.3f}〜{max(lo,hi):.3f} Hz, ピーク平均 {np.mean([q[1] for q in pk]):.2f} Hz\n")
        a.set_xlim(0, 2); a.set_title(name); a.set_xlabel("周波数 [Hz]"); a.grid(alpha=.3); a.legend(fontsize=8)
    ax[0].set_ylabel("COP前後 PSD [mm²/Hz]")
    fig.suptitle("静止立位のCOP前後スペクトルと倒立振子の固有振動数・文献値")
    fig.tight_layout(); fig.savefig(OUT / "quiet_cop_peak_vs_pendulum.png", dpi=130)
