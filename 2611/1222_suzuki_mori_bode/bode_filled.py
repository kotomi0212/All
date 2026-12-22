"""間を埋めたボード線図: 窓つき局所FRF(定常窓=小点, 遷移区間の窓=白抜き丸)、ブロック平均(大きい丸)、D2曲線(線)。"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
HERE = Path(__file__).resolve().parent
sl = pd.read_csv(HERE / "sliding_frf.csv", encoding="utf-8-sig")
ref = pd.concat([pd.read_csv(HERE / "frf_1cycle_8trials.csv", encoding="utf-8-sig"), pd.read_csv(HERE / "frf_1cycle_8trials_otsubo_seguchi.csv", encoding="utf-8-sig")])
par = pd.read_csv(HERE / "d2_fit_all_summary.csv", encoding="utf-8-sig").set_index("subject")
COL = {"suzuki_ta": "#176a78", "mori": "#d44c17", "otsubo": "#7b5ea7", "seguchi": "#555555"}
f = np.linspace(0.08, 0.56, 300); s = 2j * np.pi * f
fig, ax = plt.subplots(2, 4, figsize=(17, 7.5), sharex=True, layout="constrained")
for j, sub in enumerate(COL):
    c = COL[sub]; w = sl[sl.subject == sub]; p = par.loc[sub]; wn = 2 * np.pi * p.fn
    h = p.K * (1 + p.Tz * s) / (s ** 2 / wn ** 2 + 2 * p.zeta * s / wn + 1)
    for i, (col, y) in enumerate([("gain_ms", abs(h)), ("phase_deg", np.degrees(np.angle(h)))]):
        a = ax[i, j]
        a.plot(f, y, "-", color=c, lw=1.4, alpha=.8, label="D2" if i == 0 else None)
        a.plot(w[w.steady].f_inst, w[w.steady][col], ".", color=c, ms=4, alpha=.5, label="定常窓" if i == 0 else None)
        a.plot(w[~w.steady].f_inst, w[~w.steady][col], "o", mfc="white", mec=c, ms=5, label="遷移区間を含む窓" if i == 0 else None)
        g = ref[ref.subject == sub].groupby("frequency_hz")[col]
        m = g.apply(lambda v: np.degrees(np.angle(np.exp(1j * np.radians(v)).mean())) if col == "phase_deg" else v.mean())
        a.plot(m.index, m.values, "D", color=c, ms=8, mec="k", mew=.8, label="周期別FRFの平均" if i == 0 else None)
        a.set_xscale("log"); a.grid(color="#dce3eb", lw=.6, which="both"); a.spines[["top", "right"]].set_visible(False)
    ax[0, j].set_title(sub); ax[0, j].set_ylim(0, 12)
    ax[1, j].axhline(0, color="#8491a0", lw=.8); ax[1, j].set_ylim(-190, 190); ax[1, j].set_yticks([-180, -90, 0, 90, 180])
    ax[1, j].set_xticks([.1, .2, .3, .4, .5], ["0.1", "0.2", "0.3", "0.4", "0.5"]); ax[1, j].minorticks_off(); ax[1, j].set_xlabel("周波数 [Hz]")
ax[0, 0].set_ylabel("ゲイン [ms]"); ax[1, 0].set_ylabel("位相 [°]"); ax[0, 0].legend(frameon=False, fontsize=8)
fig.savefig(HERE / "bode_filled.png", dpi=140)
