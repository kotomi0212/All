"""A0/D2 x (ゲインのみ / 複素FRF[方法B]) の4通りを当てはめて比較。目的関数は図に併記。
 J_B = sum_i |Hbar_i - Hhat_i(theta)|^2 / v_i      (複素FRF, 方法B)
 J_G = sum_i (|Hbar_i| - |Hhat_i(theta)|)^2 / v_i   (ゲインのみ)
 Hbar_i: 5周期の複素平均, v_i = [Var(Re)+Var(Im)]/2/5。下限のみ(正値), 上限なし。"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]; plt.rcParams["mathtext.fontset"] = "cm"
HERE = Path(__file__).resolve().parent
data = pd.concat([pd.read_csv(HERE/"frf_1cycle_8trials.csv", encoding="utf-8-sig"), pd.read_csv(HERE/"frf_1cycle_8trials_otsubo_seguchi.csv", encoding="utf-8-sig")])
data["H"] = data.gain_ms*np.exp(1j*np.radians(data.phase_deg))
def a0(p, f):
    K, fn, z = p; s = 2j*np.pi*f; wn = 2*np.pi*fn; return K/(s**2/wn**2+2*z*s/wn+1)
def d2(p, f):
    K, fn, z, Tz = p; s = 2j*np.pi*f; wn = 2*np.pi*fn; return K*(1+Tz*s)/(s**2/wn**2+2*z*s/wn+1)
MODELS = {"A0": (a0, [.01, .05, .05], [[2, .3, .5], [1, .25, .2], [3, .4, 1], [5, 1, 2]]),
          "D2": (d2, [.01, .05, .05, .01], [[2, .3, .5, 1], [1, .25, .2, 1], [3, .4, 1, 2], [5, 1, 2, 5]])}
STYLE = {("A0", "G"): ("#2a9d8f", "--"), ("A0", "B"): ("#d44c17", "-"), ("D2", "G"): ("#8ab17d", "--"), ("D2", "B"): ("#7b5ea7", "-")}
OBJ = {"G": "ゲインのみ", "B": "複素FRF"}
f = np.linspace(.07, .56, 400); rows = []
fig = plt.figure(figsize=(17, 8.6))
ax = fig.subplots(2, 4, sharex=True)
for j, sub in enumerate(["suzuki_ta", "mori", "otsubo", "seguchi"]):
    g = data[data.subject == sub]; fr = np.array(sorted(g.frequency_hz.unique())); M = []; V = []
    for x in fr:
        h = g[g.frequency_hz == x].H.to_numpy(); M.append(h.mean()); V.append(np.trace(np.cov(np.c_[h.real, h.imag].T, ddof=1))/2/len(h))
    M = np.array(M); V = np.array(V)
    JB = lambda H: (abs(M-H)**2/V).sum(); JG = lambda H: ((abs(M)-abs(H))**2/V).sum()
    for (mn, ob), (c, ls) in STYLE.items():
        fn_, lo, starts = MODELS[mn]
        r = (lambda p: np.concatenate([(M-fn_(p, fr)).real/V**.5, (M-fn_(p, fr)).imag/V**.5])) if ob == "B" else (lambda p: (abs(M)-abs(fn_(p, fr)))/V**.5)
        b = min((least_squares(r, x0, bounds=(lo, [np.inf]*len(lo)), x_scale="jac") for x0 in starts), key=lambda q: q.cost)
        H = fn_(b.x, fr); h = fn_(b.x, f)
        lab = f"{mn} {OBJ[ob]}  $J_{ob}$={(JB(H) if ob=='B' else JG(H)):.1f}"
        ax[0, j].plot(f, abs(h), ls, color=c, lw=1.9, label=lab); ax[1, j].plot(f, np.degrees(np.angle(h)), ls, color=c, lw=1.9)
        rows.append(dict(subject=sub, model=mn, objective=OBJ[ob], J_B=JB(H), J_G=JG(H), **dict(zip(["K", "fn", "zeta", "Tz"], b.x))))
    ax[0, j].errorbar(fr, abs(M), yerr=np.sqrt(V), fmt="ko", capsize=3, ms=6, zorder=5, label="実測(複素平均の絶対値±SE)")
    ax[1, j].plot(fr, np.degrees(np.angle(M)), "ko", ms=6, zorder=5)
    ax[0, j].set_title(sub); ax[0, j].set_ylim(0, 2.1*abs(M).max()); ax[0, j].legend(frameon=False, fontsize=8, loc="upper left")
    ax[1, j].set_ylim(-190, 100); ax[1, j].axhline(0, color="#8491a0", lw=.8); ax[1, j].set_xlabel("周波数 [Hz]")
    for a in ax[:, j]:
        a.set_xscale("log"); a.grid(color="#dce3eb", lw=.65, which="both"); a.spines[["top", "right"]].set_visible(False)
    ax[1, j].set_xticks([.1, .2, .3, .4, .5], ["0.1", "0.2", "0.3", "0.4", "0.5"]); ax[1, j].minorticks_off(); ax[1, j].set_xlim(.08, .6)
ax[0, 0].set_ylabel("ゲイン [ms]"); ax[1, 0].set_ylabel("位相 [°]")
fig.suptitle("A0(2次遅れ)・D2(零点付き) × 目的関数(ゲインのみ / 複素FRF)", fontsize=13)
fig.text(.5, .035, r"最小化する目的関数(各周波数 $i$=0.1〜0.5 Hz, 5周期の複素平均 $\bar H_i$, 誤差分散 $v_i=[\mathrm{Var}(\mathrm{Re}\,H_c)+\mathrm{Var}(\mathrm{Im}\,H_c)]/(2\cdot5)$)" "\n"
         r"複素FRF(方法B):  $J_B=\sum_i |\bar H_i-\hat H_i(\theta)|^2 / v_i$          ゲインのみ:  $J_G=\sum_i \left(|\bar H_i|-|\hat H_i(\theta)|\right)^2 / v_i$          "
         r"$A0:\ \hat H=K/(s^2/\omega_n^2+2\zeta s/\omega_n+1)$     $D2:\ \hat H=K(1+T_z s)/(s^2/\omega_n^2+2\zeta s/\omega_n+1)$", ha="center", fontsize=10)
fig.subplots_adjust(left=.05, right=.99, top=.9, bottom=.2, wspace=.22, hspace=.12)
fig.savefig(HERE/"a0_d2_gain_vs_complex.png", dpi=140)
t = pd.DataFrame(rows); t.round(3).to_csv(HERE/"a0_d2_gain_vs_complex.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200); print(t.round(2).to_string(index=False))
