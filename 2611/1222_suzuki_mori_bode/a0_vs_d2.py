"""2次遅れ系(A0)と零点付き(D2)の比較図。平均5点+SE。A0はゲインのみ当てはめ/ゲイン+位相当てはめ、D2はゲイン+位相(WLS)。"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
HERE = Path(__file__).resolve().parent
inp = pd.read_csv(HERE/"wls_inputs.csv", encoding="utf-8-sig"); fit = pd.read_csv(HERE/"wls_fit_all.csv", encoding="utf-8-sig")
def a0(p, f):
    K, fn, z = p; s = 2j*np.pi*f; wn = 2*np.pi*fn; return K/(s**2/wn**2+2*z*s/wn+1)
def d2(p, f):
    K, fn, z, Tz = p; s = 2j*np.pi*f; wn = 2*np.pi*fn; return K*(1+Tz*s)/(s**2/wn**2+2*z*s/wn+1)
def gain_only(d):
    r = lambda p: (d.lng.to_numpy()-np.log(abs(a0(p, d.f.to_numpy()))))/d.se_lng.to_numpy()
    return min((least_squares(r, x0, bounds=([.01, .05, .05], [50, 1, 3]), x_scale="jac") for x0 in ([2, .3, .5], [1, .25, .2], [3, .4, 1])), key=lambda q: q.cost).x
f = np.linspace(.07, .56, 400); fig, ax = plt.subplots(2, 4, figsize=(16, 6.5), sharex=True, layout="constrained")
for j, sub in enumerate(["suzuki_ta", "mori", "otsubo", "seguchi"]):
    d = inp[inp.subject == sub]; F = fit[fit.subject == sub].set_index("model")
    pa = F[F.index.str.startswith("A0")].iloc[0][["K", "fn", "zeta"]].to_numpy(float)
    pd2 = F[F.index.str.startswith("D2")].iloc[0][["K", "fn", "zeta", "Tz"]].to_numpy(float); pg = gain_only(d)
    curves = [("A0 ゲインのみ当てはめ", a0(pg, f), "#2a9d8f", "--"), ("A0 ゲイン+位相", a0(pa, f), "#d44c17", "-"), ("D2 ゲイン+位相", d2(pd2, f), "#7b5ea7", "-")]
    for i, (a, y, e) in enumerate([(ax[0, j], np.exp(d.lng), np.exp(d.lng)*d.se_lng), (ax[1, j], np.degrees(d.ph), np.degrees(d.se_ph))]):
        a.errorbar(d.f, y, yerr=e, fmt="ko", capsize=3, ms=6, label="実測(平均±SE)", zorder=5)
        for lab, h, c, ls in curves:
            a.plot(f, abs(h) if i == 0 else np.degrees(np.angle(h)), ls, color=c, lw=1.8, label=lab)
        a.set_xscale("log"); a.grid(color="#dce3eb", lw=.65, which="both"); a.spines[["top", "right"]].set_visible(False)
    ax[0, j].set_title(sub); ax[0, j].set_ylim(0, 1.25*np.exp(d.lng).max()); ax[1, j].set_ylim(-190, 100)
    ax[1, j].axhline(0, color="#8491a0", lw=.8); ax[1, j].set_xticks([.1, .2, .3, .4, .5], ["0.1", "0.2", "0.3", "0.4", "0.5"]); ax[1, j].minorticks_off(); ax[1, j].set_xlim(.08, .6); ax[1, j].set_xlabel("周波数 [Hz]")
ax[0, 0].set_ylabel("ゲイン [ms]"); ax[1, 0].set_ylabel("位相 [°]"); ax[0, 0].legend(frameon=False, fontsize=8)
fig.savefig(HERE/"a0_vs_d2.png", dpi=140)
