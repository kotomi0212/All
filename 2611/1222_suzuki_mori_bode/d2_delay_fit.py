"""D2(零点付き2次)に無駄時間を足したモデル D2τ を、複素FRF(方法B)で当てはめ、D2と比較。
 J_B = sum_i |Hbar_i - Hhat_i|^2 / v_i,  v_i=[Var(Re)+Var(Im)]/(2*5)
 D2τ: Hhat = K(1+Tz s)/(s^2/wn^2+2 z s/wn+1) e^{-s tau}。下限のみ(正値、tau>=0)、上限なし。"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]; plt.rcParams["mathtext.fontset"] = "cm"
HERE = Path(__file__).resolve().parent
data = pd.concat([pd.read_csv(HERE/"frf_1cycle_8trials.csv", encoding="utf-8-sig"), pd.read_csv(HERE/"frf_1cycle_8trials_otsubo_seguchi.csv", encoding="utf-8-sig")])
data["H"] = data.gain_ms*np.exp(1j*np.radians(data.phase_deg))
def d2(p, f):
    K, fn, z, Tz = p[:4]; s = 2j*np.pi*f; wn = 2*np.pi*fn; return K*(1+Tz*s)/(s**2/wn**2+2*z*s/wn+1)
def d2t(p, f): return d2(p, f)*np.exp(-2j*np.pi*f*p[4])
S4 = [[2, .3, .5, 1], [1, .25, .2, 1], [3, .4, 1, 2], [5, 1, 2, 5]]
ST = {"D2": (S4, [.01, .05, .05, .01]), "D2τ": ([s+[t] for s in S4 for t in (.02, .1, .3, .6)], [.01, .05, .05, .01, 0.])}
FN = {"D2": d2, "D2τ": d2t}; COL = {"D2": "#7b5ea7", "D2τ": "#0b8f5a"}
f = np.linspace(.07, .56, 400); rows = []
fig = plt.figure(figsize=(17, 8.8)); ax = fig.subplots(2, 4, sharex=True)
for j, sub in enumerate(["suzuki_ta", "mori", "otsubo", "seguchi"]):
    g = data[data.subject == sub]; fr = np.array(sorted(g.frequency_hz.unique())); M = []; V = []
    for x in fr:
        h = g[g.frequency_hz == x].H.to_numpy(); M.append(h.mean()); V.append(np.trace(np.cov(np.c_[h.real, h.imag].T, ddof=1))/2/len(h))
    M = np.array(M); V = np.array(V)
    for mn in ST:
        fn_ = FN[mn]; starts, lo = ST[mn]
        r = lambda p: np.concatenate([(M-fn_(p, fr)).real/V**.5, (M-fn_(p, fr)).imag/V**.5])
        b = min((least_squares(r, x0, bounds=(lo, [np.inf]*len(lo)), x_scale="jac") for x0 in starts), key=lambda q: q.cost)
        J = 2*b.cost; k = len(lo); h = fn_(b.x, f)
        ax[0, j].plot(f, abs(h), "-", color=COL[mn], lw=2, label=f"{mn}  $J_B$={J:.1f}  AIC={J+2*k:.1f}"); ax[1, j].plot(f, np.degrees(np.angle(h)), "-", color=COL[mn], lw=2)
        rows.append(dict(subject=sub, model=mn, k=k, J_B=J, AIC=J+2*k, BIC=J+k*np.log(10), K=b.x[0], fn=b.x[1], zeta=b.x[2], Tz=b.x[3], tau=b.x[4] if k == 5 else np.nan))
    ax[0, j].errorbar(fr, abs(M), yerr=np.sqrt(V), fmt="ko", capsize=3, ms=6, zorder=5, label="実測(複素平均の絶対値±SE)")
    ax[1, j].plot(fr, np.degrees(np.angle(M)), "ko", ms=6, zorder=5)
    ax[0, j].set_title(sub); ax[0, j].set_ylim(0, 1.8*abs(M).max()); ax[0, j].legend(frameon=False, fontsize=8, loc="upper left")
    ax[1, j].set_ylim(-190, 100); ax[1, j].axhline(0, color="#8491a0", lw=.8); ax[1, j].set_xlabel("周波数 [Hz]")
    for a in ax[:, j]: a.set_xscale("log"); a.grid(color="#dce3eb", lw=.65, which="both"); a.spines[["top", "right"]].set_visible(False)
    ax[1, j].set_xticks([.1, .2, .3, .4, .5], ["0.1", "0.2", "0.3", "0.4", "0.5"]); ax[1, j].minorticks_off(); ax[1, j].set_xlim(.08, .6)
ax[0, 0].set_ylabel("ゲイン [ms]"); ax[1, 0].set_ylabel("位相 [°]")
fig.suptitle("D2(零点付き2次) と D2τ(D2+無駄時間) — 複素FRF当てはめ", fontsize=13)
fig.text(.5, .035, r"最小化する目的関数(5周期の複素平均 $\bar H_i$, 誤差分散 $v_i=[\mathrm{Var}(\mathrm{Re}\,H_c)+\mathrm{Var}(\mathrm{Im}\,H_c)]/(2\cdot5)$, $n=10$)" "\n"
         r"複素FRF(方法B):  $J_B=\sum_i |\bar H_i-\hat H_i(\theta)|^2 / v_i$          $\hat H=\dfrac{K(1+T_z s)}{s^2/\omega_n^2+2\zeta s/\omega_n+1}\,e^{-s\tau}$  ($D2$ は $\tau=0$)", ha="center", fontsize=10)
fig.subplots_adjust(left=.05, right=.99, top=.9, bottom=.2, wspace=.22, hspace=.12)
fig.savefig(HERE/"d2_delay_fit.png", dpi=140)
t = pd.DataFrame(rows); t["dAIC"] = t.AIC-t.groupby("subject").AIC.transform("min"); t.round(3).to_csv(HERE/"d2_delay_fit.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200); print(t.round(3).to_string(index=False))
