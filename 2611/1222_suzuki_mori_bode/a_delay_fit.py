"""2次遅れ+無駄時間(A)を、ゲインのみ / 複素FRF(方法B)で当てはめる。参考にA0(無駄時間なし)・D2の複素FRF当てはめも重ねる。
 J_B = sum_i |Hbar_i - Hhat_i|^2 / v_i ,  J_G = sum_i (|Hbar_i|-|Hhat_i|)^2 / v_i ,  v_i=[Var(Re)+Var(Im)]/(2*5)
 A: Hhat = K wn^2/(s^2+2 z wn s+wn^2) e^{-s tau}。下限のみ(正値)、上限なし。"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]; plt.rcParams["mathtext.fontset"] = "cm"
HERE = Path(__file__).resolve().parent
data = pd.concat([pd.read_csv(HERE/"frf_1cycle_8trials.csv", encoding="utf-8-sig"), pd.read_csv(HERE/"frf_1cycle_8trials_otsubo_seguchi.csv", encoding="utf-8-sig")])
data["H"] = data.gain_ms*np.exp(1j*np.radians(data.phase_deg))
def core(K, fn, z, f):
    s = 2j*np.pi*f; wn = 2*np.pi*fn; return K/(s**2/wn**2+2*z*s/wn+1)
def ma(p, f): return core(*p[:3], f)*np.exp(-2j*np.pi*f*p[3])
def a0(p, f): return core(*p, f)
def d2(p, f):
    s = 2j*np.pi*f; return core(*p[:3], f)*(1+p[3]*s)
S3 = [[2, .3, .5], [1, .25, .2], [3, .4, 1], [5, 1, 2]]
ST = {"A": ([s+[t] for s in S3 for t in (.05, .2, .5, 1.)], [.01, .05, .05, 0.]), "A0": (S3, [.01, .05, .05]), "D2": ([s+[t] for s in S3 for t in (1., 2.)], [.01, .05, .05, .01])}
FN = {"A": ma, "A0": a0, "D2": d2}
CURVES = [("A", "B", "#0b3d91", "-", 2.2, "A 2次遅れ+無駄時間 複素FRF"),
          ("A0", "B", "#d44c17", ":", 1.5, "A0 無駄時間なし 複素FRF(参考)"), ("D2", "B", "#7b5ea7", ":", 1.5, "D2 零点付き 複素FRF(参考)")]
f = np.linspace(.07, .56, 400); rows = []
fig = plt.figure(figsize=(17, 8.8)); ax = fig.subplots(2, 4, sharex=True)
for j, sub in enumerate(["suzuki_ta", "mori", "otsubo", "seguchi"]):
    g = data[data.subject == sub]; fr = np.array(sorted(g.frequency_hz.unique())); M = []; V = []
    for x in fr:
        h = g[g.frequency_hz == x].H.to_numpy(); M.append(h.mean()); V.append(np.trace(np.cov(np.c_[h.real, h.imag].T, ddof=1))/2/len(h))
    M = np.array(M); V = np.array(V)
    JB = lambda H: (abs(M-H)**2/V).sum(); JG = lambda H: ((abs(M)-abs(H))**2/V).sum()
    for mn, ob, c, ls, lw, name in CURVES:
        fn_ = FN[mn]; starts, lo = ST[mn]
        r = (lambda p: np.concatenate([(M-fn_(p, fr)).real/V**.5, (M-fn_(p, fr)).imag/V**.5])) if ob == "B" else (lambda p: (abs(M)-abs(fn_(p, fr)))/V**.5)
        b = min((least_squares(r, x0, bounds=(lo, [np.inf]*len(lo)), x_scale="jac") for x0 in starts), key=lambda q: q.cost)
        H = fn_(b.x, fr); h = fn_(b.x, f); J = JB(H) if ob == "B" else JG(H)
        ax[0, j].plot(f, abs(h), ls, color=c, lw=lw, label=f"{name}  $J_{ob}$={J:.1f}"); ax[1, j].plot(f, np.degrees(np.angle(h)), ls, color=c, lw=lw)
        rows.append(dict(subject=sub, model=mn, objective="ゲインのみ" if ob == "G" else "複素FRF", J_B=JB(H), J_G=JG(H), **dict(zip(["K", "fn", "zeta", "tau_or_Tz"], b.x))))
    ax[0, j].errorbar(fr, abs(M), yerr=np.sqrt(V), fmt="ko", capsize=3, ms=6, zorder=5, label="実測(複素平均の絶対値±SE)")
    ax[1, j].plot(fr, np.degrees(np.angle(M)), "ko", ms=6, zorder=5)
    ax[0, j].set_title(sub); ax[0, j].set_ylim(0, 2.3*abs(M).max()); ax[0, j].legend(frameon=False, fontsize=7.5, loc="upper left")
    ax[1, j].set_ylim(-190, 100); ax[1, j].axhline(0, color="#8491a0", lw=.8); ax[1, j].set_xlabel("周波数 [Hz]")
    for a in ax[:, j]: a.set_xscale("log"); a.grid(color="#dce3eb", lw=.65, which="both"); a.spines[["top", "right"]].set_visible(False)
    ax[1, j].set_xticks([.1, .2, .3, .4, .5], ["0.1", "0.2", "0.3", "0.4", "0.5"]); ax[1, j].minorticks_off(); ax[1, j].set_xlim(.08, .6)
ax[0, 0].set_ylabel("ゲイン [ms]"); ax[1, 0].set_ylabel("位相 [°]")
fig.suptitle("2次遅れ+無駄時間(A) 複素FRF当てはめ(ゲインのみの当てはめは τ が決まらないため除外)", fontsize=13)
fig.text(.5, .035, r"最小化する目的関数(5周期の複素平均 $\bar H_i$, 誤差分散 $v_i=[\mathrm{Var}(\mathrm{Re}\,H_c)+\mathrm{Var}(\mathrm{Im}\,H_c)]/(2\cdot5)$)" "\n"
         r"複素FRF(方法B):  $J_B=\sum_i |\bar H_i-\hat H_i(\theta)|^2 / v_i$          ゲインのみ:  $J_G=\sum_i \left(|\bar H_i|-|\hat H_i(\theta)|\right)^2 / v_i$          "
         r"$A:\ \hat H=\dfrac{K}{s^2/\omega_n^2+2\zeta s/\omega_n+1}\,e^{-s\tau}$", ha="center", fontsize=10)
fig.subplots_adjust(left=.05, right=.99, top=.9, bottom=.2, wspace=.22, hspace=.12)
fig.savefig(HERE/"a_delay_fit.png", dpi=140)
t = pd.DataFrame(rows); t.round(3).to_csv(HERE/"a_delay_fit.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200); print(t.round(3).to_string(index=False))
