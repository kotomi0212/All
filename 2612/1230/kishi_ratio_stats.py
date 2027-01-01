"""kishi 12/30 点群壁: 頭部固定5試行 vs 空間固定5試行 の帯域RMS(試行ごと)を比較。
対数RMSで Welch t検定 + 厳密並べ替え検定(252通り)。比=幾何平均比(空間/頭部), 95%CIはlog差のt区間。"""
import sys, itertools
from pathlib import Path
import numpy as np
from scipy import stats
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1228"))
import plot_ito_mura_cop_overlay as C
import plot_ito_mura_head_acc_overlay as A
FS = 100.0
HL = [(n, "dots_head_locked") for n in ("002", "003", "006", "007", "010")]
WL = [(n, "dots_world_locked") for n in ("001", "004", "005", "008", "009")]
for M in (C, A): M.DATE["kishi"] = "20261230"
def amp(x):
    t = np.arange(len(x)) / FS; x = x - np.polyval(np.polyfit(t, x, 1), t); w = np.hanning(len(x))
    return np.fft.rfftfreq(len(x), 1 / FS), np.abs(np.fft.rfft(x * w)) * 2 / w.sum()
def brms(x, lo, hi):
    f, a = amp(x); m = (f >= lo) & (f < hi); return np.sqrt(np.mean(a[m] ** 2))
def perm_p(a, b):
    v = np.r_[a, b]; obs = abs(a.mean() - b.mean()); n = len(a); c = 0; tot = 0
    for idx in itertools.combinations(range(len(v)), n):
        m = np.zeros(len(v), bool); m[list(idx)] = True
        c += abs(v[m].mean() - v[~m].mean()) >= obs - 1e-12; tot += 1
    return c / tot
BANDS = [(0.05, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 1.0)]
for nm, getx in (("COP前後", lambda n, k: C.load("kishi", n, k)), ("頭部前後加速度", lambda n, k: A.load("kishi", n, k)[0])):
    X = {"h": [getx(*t) for t in HL], "w": [getx(*t) for t in WL]}
    print(f"\n== {nm} ==  帯域[Hz] | 比(空間/頭部) 95%CI | Welch p | 並べ替え p")
    for lo, hi in BANDS:
        h = np.log([brms(x, lo, hi) for x in X["h"]]); w = np.log([brms(x, lo, hi) for x in X["w"]])
        d = w.mean() - h.mean(); r = stats.ttest_ind(w, h, equal_var=False)
        se = np.sqrt(w.var(ddof=1) / 5 + h.var(ddof=1) / 5); dfw = r.df; tc = stats.t.ppf(.975, dfw)
        print(f"{lo:.2f}-{hi:.2f} | {np.exp(d):.2f} [{np.exp(d-tc*se):.2f}, {np.exp(d+tc*se):.2f}] | {r.pvalue:.3f} | {perm_p(w, h):.3f}")
