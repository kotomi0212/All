"""方法B(複素FRFの重み付き最小二乗 J=Σ|H_i-Ĥ_i|²/v_i)で A0 と D2 を当てはめ、被験者ごとに図を出力。"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
HERE = Path(__file__).resolve().parent
data = pd.concat([pd.read_csv(HERE/"frf_1cycle_8trials.csv", encoding="utf-8-sig"), pd.read_csv(HERE/"frf_1cycle_8trials_otsubo_seguchi.csv", encoding="utf-8-sig")])
data["H"] = data.gain_ms*np.exp(1j*np.radians(data.phase_deg))
def a0(p, f):
    K, fn, z = p; s = 2j*np.pi*f; wn = 2*np.pi*fn; return K/(s**2/wn**2+2*z*s/wn+1)
def d2(p, f):
    K, fn, z, Tz = p; s = 2j*np.pi*f; wn = 2*np.pi*fn; return K*(1+Tz*s)/(s**2/wn**2+2*z*s/wn+1)
MODELS = {"A0 (2次遅れ)": (a0, [-np.inf]*3, [np.inf]*3, [[2, .3, .5], [1, .25, .2], [3, .4, 1], [5, 1, 2]] + [list(x) for x in np.random.default_rng(0).normal(0, 2, (40, 3))], ["K", "fn", "zeta"]),
          "D2 (零点付き)": (d2, [-np.inf]*4, [np.inf]*4, [[2, .3, .5, 1], [1, .25, .2, 1], [3, .4, 1, 2], [5, 1, 2, 5]] + [list(x) for x in np.random.default_rng(0).normal(0, 2, (40, 4))], ["K", "fn", "zeta", "Tz"])}
COL = {"A0 (2次遅れ)": "#d44c17", "D2 (零点付き)": "#7b5ea7"}
f = np.linspace(.07, .56, 400); rows = []
for sub, g in data.groupby("subject"):
    fr = np.array(sorted(g.frequency_hz.unique())); M = []; V = []
    for x in fr:
        h = g[g.frequency_hz == x].H.to_numpy(); M.append(h.mean()); V.append(np.trace(np.cov(np.c_[h.real, h.imag].T, ddof=1))/2/len(h))
    M = np.array(M); V = np.array(V)
    fig, ax = plt.subplots(2, 1, figsize=(7, 7.5), sharex=True, layout="constrained"); res = {}
    for name, (fn_, lo, hi, starts, names) in MODELS.items():
        r = lambda p: np.concatenate([((M-fn_(p, fr)).real)/np.sqrt(V), ((M-fn_(p, fr)).imag)/np.sqrt(V)])
        b = min((least_squares(r, x0, bounds=(lo, hi), x_scale="jac") for x0 in starts), key=lambda q: q.cost)
        k = len(lo); chi2 = 2*b.cost; hit = [n for n, v, l, h_ in zip(names, b.x, lo, hi) if abs(v-l) < 1e-6*max(1, l) or abs(v-h_) < 1e-6*max(1, h_)]
        res[name] = (b.x, chi2, k, hit); h = fn_(b.x, f)
        lab = f"{name}  χ²={chi2:.1f}" + ("  ※境界" if hit else "")
        ax[0].plot(f, abs(h), "-", color=COL[name], lw=2, label=lab); ax[1].plot(f, np.degrees(np.angle(h)), "-", color=COL[name], lw=2)
        rows.append(dict(subject=sub, model=name, chi2=chi2, k=k, n=10, AIC=chi2+2*k, BIC=chi2+k*np.log(10), bound_hit=",".join(hit), **dict(zip(names, b.x))))
    d = g
    ax[0].plot(d.frequency_hz, d.gain_ms, "o", color="#888888", alpha=.35, ms=5); ax[1].plot(d.frequency_hz, d.phase_deg, "o", color="#888888", alpha=.35, ms=5)
    ax[0].errorbar(fr, abs(M), yerr=np.sqrt(V), fmt="ko", capsize=3, ms=7, label="実測 |複素平均|(±SE)", zorder=5)
    ax[1].plot(fr, np.degrees(np.angle(M)), "ko", ms=7, zorder=5)
    for a in ax: a.set_xscale("log"); a.grid(color="#dce3eb", lw=.65, which="both"); a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylim(0, None); ax[0].set_ylabel("ゲイン [ms]"); ax[0].legend(frameon=False, fontsize=9); ax[0].set_title(f"{sub}  複素FRF重み付き最小二乗(境界なし)")
    ax[1].set_ylabel("位相 [°]"); ax[1].axhline(0, color="#8491a0", lw=.8); ax[1].set_ylim(-190, 190); ax[1].set_yticks([-180, -90, 0, 90, 180])
    ax[1].set_xticks([.1, .2, .3, .4, .5], ["0.1", "0.2", "0.3", "0.4", "0.5"]); ax[1].minorticks_off(); ax[1].set_xlim(.08, .6); ax[1].set_xlabel("周波数 [Hz]")
    fig.savefig(HERE/f"complex_a0_d2_free_{sub}.png", dpi=140); plt.close(fig)
df = pd.DataFrame(rows); df["dAIC"] = df.AIC-df.groupby("subject").AIC.transform("min"); df["dBIC"] = df.BIC-df.groupby("subject").BIC.transform("min")
df.to_csv(HERE/"complex_a0_d2_free.csv", index=False, encoding="utf-8-sig"); pd.set_option("display.width", 220); print(df.round(3).to_string())
