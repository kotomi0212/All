"""平均5点に当てはめたD2曲線(means_fit_all.csv)を、周期別FRFの実測(平均+最小〜最大, 各周期の点)に重ねる。"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
HERE = Path(__file__).resolve().parent
data = pd.concat([pd.read_csv(HERE / "frf_1cycle_8trials.csv", encoding="utf-8-sig"), pd.read_csv(HERE / "frf_1cycle_8trials_otsubo_seguchi.csv", encoding="utf-8-sig")])
fit = pd.read_csv(HERE / "means_fit_all.csv", encoding="utf-8-sig"); fit = fit[fit.model.str.startswith("D2")].set_index("subject")
COL = {"suzuki_ta": "#176a78", "mori": "#d44c17", "otsubo": "#7b5ea7", "seguchi": "#555555"}
MK = {"suzuki_ta": "o", "mori": "o", "otsubo": "D", "seguchi": "s"}
f = np.linspace(0.07, 0.56, 400); s = 2j * np.pi * f


def stats(v, phase):
    if phase:
        m = np.degrees(np.angle(np.exp(1j * np.radians(v)).mean())); w = m + (v - m + 180) % 360 - 180
        return m, m - w.min(), w.max() - m
    return v.mean(), v.mean() - v.min(), v.max() - v.mean()


fig, ax = plt.subplots(2, 1, figsize=(8, 7.5), sharex=True, layout="constrained")
for sub, c in COL.items():
    p = fit.loc[sub]; wn = 2 * np.pi * p.fn; h = p.K * (1 + p.Tz * s) / (s ** 2 / wn ** 2 + 2 * p.zeta * s / wn + 1)
    d = data[data.subject == sub]
    for a, col, ph, y in [(ax[0], "gain_ms", False, abs(h)), (ax[1], "phase_deg", True, np.degrees(np.angle(h)))]:
        a.plot(f, y, "-", color=c, lw=1.8, label=f"{sub} D2(平均で当てはめ)")
        a.plot(d.frequency_hz, d[col], MK[sub], color=c, alpha=.25, ms=4)
        st = [(fr, *stats(g[col].to_numpy(), ph)) for fr, g in d.groupby("frequency_hz")]
        a.errorbar([x[0] for x in st], [x[1] for x in st], yerr=[[x[2] for x in st], [x[3] for x in st]], fmt=MK[sub], color=c, capsize=3, ms=6)
for a in ax:
    a.set_xscale("log"); a.grid(color="#dce3eb", lw=.65, which="both"); a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylim(0, None); ax[0].set_ylabel("ゲイン（目標重心変位／刺激速度）[ms]"); ax[0].legend(frameon=False, fontsize=9)
ax[1].set_ylabel("位相 [°]"); ax[1].axhline(0, color="#8491a0", lw=.8); ax[1].set_ylim(-190, 190); ax[1].set_yticks([-180, -90, 0, 90, 180])
ax[1].set_xticks([.1, .2, .3, .4, .5], ["0.1", "0.2", "0.3", "0.4", "0.5"]); ax[1].minorticks_off(); ax[1].set_xlabel("周波数 [Hz]"); ax[1].set_xlim(.08, .6)
fig.savefig(HERE / "d2_means_fit.png", dpi=150)
