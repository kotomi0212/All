"""4人の周期別FRF(ゲイン・位相・コヒーレンス)に零点付き2次系D2の当てはめ曲線を重ね、SVGで出力する。"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fit_models as fm
from nodelay_fit import model_d2  # D2を登録
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]; plt.rcParams["svg.fonttype"] = "none"
data = pd.concat([pd.read_csv(HERE / f, encoding="utf-8-sig") for f in ("frf_1cycle_8trials.csv", "frf_1cycle_8trials_otsubo_seguchi.csv")])
SUBJ = ["suzuki_ta", "mori", "otsubo", "seguchi"]
COL = {"suzuki_ta": "#176a78", "mori": "#d44c17", "otsubo": "#7b5ea7", "seguchi": "#555555"}
f = np.geomspace(0.08, 0.55, 300)
fig, ax = plt.subplots(3, 4, figsize=(13, 8), sharex=True, layout="constrained")
for j, s in enumerate(SUBJ):
    d = data[data.subject == s]; r = fm.fit(d, "D2 零点付き2次"); hm = r["fn"](r["x"], f, False)
    ph = np.degrees(np.angle(np.exp(1j * np.radians(d.phase_deg)).groupby(d.frequency_hz).transform("mean")))
    phw = ph + (d.phase_deg - ph + 180) % 360 - 180   # 周波数ごとの平均位相まわりで折り返し
    mh = (d.gain_ms * np.exp(1j * np.radians(d.phase_deg))).groupby(d.frequency_hz).mean()
    c = COL[s]
    ax[0, j].plot(d.frequency_hz, d.gain_ms, ".", color=c, alpha=.35); ax[0, j].plot(mh.index, abs(mh), "o", color=c, mfc="w")
    ax[1, j].plot(d.frequency_hz, phw, ".", color=c, alpha=.35); ax[1, j].plot(mh.index, np.degrees(np.angle(mh)), "o", color=c, mfc="w")
    ax[2, j].plot(d.frequency_hz, d.coherence, ".", color=c, alpha=.35); ax[2, j].plot(mh.index, d.groupby("frequency_hz").coherence.mean(), "o", color=c, mfc="w")
    ax[0, j].plot(f, abs(hm), "k-", lw=1.6); ax[1, j].plot(f, np.degrees(np.angle(hm)), "k-", lw=1.6)
    p = r["params"]
    ax[0, j].set_title(f"{s}\nK={p['K']:.2f}, fn={p['fn']:.2f} Hz, ζ={p['zeta']:.2f}, Tz={p['Tz']:.2f} s", fontsize=9)
    ax[2, j].set_xlabel("周波数 [Hz]"); ax[2, j].set_ylim(0, 1)
    for a in ax[:, j]:
        a.set_xscale("log"); a.grid(color="#dce3eb", lw=.65); a.spines[["top", "right"]].set_visible(False)
        a.set_xticks([.1, .2, .3, .5]); a.set_xticklabels(["0.1", "0.2", "0.3", "0.5"]); a.minorticks_off()
for a, l in zip(ax[:, 0], ["ゲイン [ms]", "位相 [°]", "コヒーレンス"]): a.set_ylabel(l)
for a in ax[1]: a.axhline(0, color="#8491a0", lw=.8)
ax[0, 0].plot([], [], "o", mfc="w", color="#555", label="周期平均(複素)"); ax[0, 0].plot([], [], ".", color="#555", label="各周期"); ax[0, 0].plot([], [], "k-", label="D2 当てはめ"); ax[0, 0].legend(frameon=False, fontsize=8)
fig.savefig(HERE / "d2_bode_4subjects.svg")
