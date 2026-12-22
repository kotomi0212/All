"""4人(suzuki_ta, mori, otsubo, seguchi)の周期別FRFに零点付き2次系D2(無駄時間なし)を個人別に当てはめ、AIC/BIC・FRFのR^2・波形VAFを出す。

D2: G(s) = K (1+Tz s) / (s^2/wn^2 + 2 z s/wn + 1)     パラメータ K, fn, zeta, Tz
FRF当てはめ・重みは fit_models.py / nodelay_fit.py と同じ(コヒーレンス由来の重み, 複素対数残差, n=2×点数=50)。
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1220_otsubo_sweep")); sys.path.insert(0, str(HERE.parent / "261130")); sys.path.insert(0, str(HERE))
import fit_models as fm
from nodelay_fit import model_d2, frf_r2            # D2をfm.MODELSに登録する
from waveform_fit import CONDITION, SOURCE, RATE, load_trial, predict, vaf, source_file
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]

NAME = "D2 零点付き2次"
# 被験者: (日付, 試行番号)
SUBJ = {"suzuki_ta": ("20261221", range(1, 9)), "mori": ("20261222", range(1, 9)),
        "otsubo": ("20261222", range(11, 19)), "seguchi": ("20261222", range(101, 109))}
COL = {"suzuki_ta": "#176a78", "mori": "#d44c17", "otsubo": "#7b5ea7", "seguchi": "#555555"}
MK = {"suzuki_ta": "o", "mori": "o", "otsubo": "D", "seguchi": "s"}

data = pd.concat([pd.read_csv(HERE / "frf_1cycle_8trials.csv", encoding="utf-8-sig"),
                  pd.read_csv(HERE / "frf_1cycle_8trials_otsubo_seguchi.csv", encoding="utf-8-sig")])


def stats(v, phase):
    if phase:
        m = np.degrees(np.angle(np.exp(1j * np.radians(v)).mean())); w = m + (v - m + 180) % 360 - 180
        return m, m - w.min(), w.max() - m
    return v.mean(), v.mean() - v.min(), v.max() - v.mean()


rows, fits = [], {}
for subject, (date, trials) in SUBJ.items():
    d = data[data.subject == subject]
    r = fm.fit(d, NAME); fits[subject] = r
    folder = SOURCE / f"{date}_{subject}_{CONDITION.removeprefix('study_')}_{trials[0]:03}"
    stim = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]
    time = np.arange(round(stim["duration_s"] * RATE) + 1) / RATE
    loaded = [load_trial(SOURCE, t, time, subject, date, CONDITION) for t in trials]
    U = np.array([v for v, *_ in loaded]); Y = np.array([t for _, t, *_ in loaded])
    P = np.array([predict(time, u, model_d2, r["x"]) for u in U])
    vafs = {}
    for b in stim["frequency_blocks"]:
        s, e = b["analysis_interval_s"]; m = (time >= s) & (time <= e)
        vafs[b["frequency_hz"]] = np.mean([vaf(Y[k][m], P[k][m], time[m]) for k in range(len(U))])
    rows.append(dict(subject=subject, n=r["n"], k=r["k"], chi2=round(r["chi2"], 1), AIC=round(r["AIC"], 1), BIC=round(r["BIC"], 1),
                     R2_frf=round(frf_r2(d, model_d2, r["x"], False), 3), VAF_all=round(np.mean(list(vafs.values())), 3),
                     VAF_02_04=round(np.mean([vafs[f] for f in (0.2, 0.3, 0.4)]), 3), **{k: round(v, 3) for k, v in r["params"].items()}))
t = pd.DataFrame(rows); t.to_csv(HERE / "d2_fit_all_summary.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200); print(t.to_string(index=False))

f = np.linspace(0.07, 0.56, 400)
fig, ax = plt.subplots(2, 1, figsize=(8, 7.5), sharex=True, layout="constrained")
for subject, r in fits.items():
    c = COL[subject]; h = model_d2(r["x"], f); d = data[data.subject == subject]
    for a, col, ph, y in [(ax[0], "gain_ms", False, abs(h)), (ax[1], "phase_deg", True, np.degrees(np.angle(h)))]:
        a.plot(f, y, "-", color=c, lw=1.8, label=f"{subject} D2")
        a.plot(d.frequency_hz, d[col], MK[subject], color=c, alpha=.25, ms=4)
        st = [(fr, *stats(g[col].to_numpy(), ph)) for fr, g in d.groupby("frequency_hz")]
        a.errorbar([x[0] for x in st], [x[1] for x in st], yerr=[[x[2] for x in st], [x[3] for x in st]], fmt=MK[subject], color=c, capsize=3, ms=6)
for a in ax:
    a.set_xscale("log"); a.grid(color="#dce3eb", lw=.65, which="both"); a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylim(0, None); ax[0].set_ylabel("ゲイン（目標重心変位／刺激速度）[ms]"); ax[0].legend(frameon=False, fontsize=9)
ax[1].set_ylabel("位相 [°]"); ax[1].axhline(0, color="#8491a0", lw=.8); ax[1].set_ylim(-190, 190); ax[1].set_yticks([-180, -90, 0, 90, 180])
ax[1].set_xticks([.1, .2, .3, .4, .5], ["0.1", "0.2", "0.3", "0.4", "0.5"]); ax[1].minorticks_off(); ax[1].set_xlabel("周波数 [Hz]"); ax[1].set_xlim(.08, .6)
fig.savefig(HERE / "d2_fit_all.png", dpi=150)
