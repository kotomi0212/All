"""kishi 12/30 COP: 空間固定/頭部固定の振幅比(帯域ごと)と、46周波数刺激のFRF(ゲイン・コヒーレンス)の周波数対応を比較。
比 = 1/3オクターブ帯域RMS(試行ごと)の幾何平均比(空間/頭部), 並べ替え検定(252通り)。"""
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1228"))
import plot_ito_mura_cop_overlay as C
C.DATE["kishi"] = "20261230"
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
FS = 100.0
HL = [(n, "dots_head_locked") for n in ("002", "003", "006", "007", "010")]
WL = [(n, "dots_world_locked") for n in ("001", "004", "005", "008", "009")]
def amp(x):
    t = np.arange(len(x)) / FS; x = x - np.polyval(np.polyfit(t, x, 1), t); w = np.hanning(len(x))
    return np.fft.rfftfreq(len(x), 1 / FS), np.abs(np.fft.rfft(x * w)) * 2 / w.sum()
def brms(x, lo, hi):
    f, a = amp(x); m = (f >= lo) & (f < hi); return np.sqrt(np.mean(a[m] ** 2))
def perm_p(a, b):
    v = np.r_[a, b]; obs = abs(a.mean() - b.mean()); c = tot = 0
    for idx in itertools.combinations(range(len(v)), len(a)):
        m = np.zeros(len(v), bool); m[list(idx)] = True; c += abs(v[m].mean() - v[~m].mean()) >= obs - 1e-12; tot += 1
    return c / tot
X = {"h": [C.load("kishi", n, k) for n, k in HL], "w": [C.load("kishi", n, k) for n, k in WL]}
cen = np.geomspace(0.06, 0.45, 14)
rows = []
for c in cen:
    lo, hi = c * 2 ** (-1 / 6), c * 2 ** (1 / 6)
    h = np.log([brms(x, lo, hi) for x in X["h"]]); w = np.log([brms(x, lo, hi) for x in X["w"]])
    rows.append((c, np.exp(w.mean() - h.mean()), perm_p(w, h)))
R = pd.DataFrame(rows, columns=["f", "ratio", "p"])
F = pd.read_csv(HERE / "kishi_46freq_cop_frf.csv")
# FRFを同じ1/3oct帯域で平均(ゲイン=幾何平均, コヒーレンス=算術平均)
g, ch = [], []
for c in cen:
    m = (F.freq_hz >= c * 2 ** (-1 / 6)) & (F.freq_hz < c * 2 ** (1 / 6))
    g.append(np.exp(np.log(F.gain_smoothed[m]).mean())); ch.append(F.coherence_smoothed[m].mean())
R["frf_gain"], R["frf_coh"] = g, ch
R.to_csv(HERE / "kishi_cop_ratio_vs_frf.csv", index=False)
print(R.round(3).to_string())
for col in ("frf_gain", "frf_coh"):
    r = stats.spearmanr(np.log(R.ratio), R[col]); print(f"Spearman(log比, {col}) = {r.statistic:.2f} (p={r.pvalue:.3f}, n={len(R)})")
fig, ax = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
ax[0].plot(R.f, R.ratio, "g-o"); ax[0].axhline(1, c="gray", lw=.8)
sig = R.p < .05; ax[0].plot(R.f[sig], R.ratio[sig], "r*", ms=14, label="並べ替え検定 p<0.05")
ax[0].set_ylabel("COP振幅比 空間固定/頭部固定"); ax[0].legend(fontsize=8)
ax[1].plot(R.f, R.frf_gain, "k-o"); ax[1].set_ylabel("46周波数FRFゲイン\n[mm/(m/s)]")
ax[2].plot(R.f, R.frf_coh, "k-o"); ax[2].axhline(.029, c="gray", ls="--", lw=.8); ax[2].set_ylabel("FRFコヒーレンス"); ax[2].set_xlabel("周波数 [Hz] (1/3オクターブ帯域中心)")
for a in ax: a.grid(alpha=.3); a.axvspan(.1, .2, color="orange", alpha=.12)
ax[0].set_title("kishi 12/30 COP: 視覚条件による振幅比と46周波数FRFの比較(橙=0.1–0.2 Hz)")
plt.tight_layout(); plt.savefig(HERE / "kishi_cop_ratio_vs_frf.png", dpi=140)
