"""kishi 12/30 COP FRF(0.10-0.25 Hz)への伝達関数フィット。入力=VR速度, 出力=前後COM変位[mm]。
目的関数: J = sum_k w_k |H_k - G(j2πf_k)|^2 , w_k = γ²_k/(1-γ²_k) (ビンごとのFRF H_k, γ²は平滑化コヒーレンス)"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
HERE = Path(__file__).resolve().parent
B = pd.read_csv(HERE / "kishi_46freq_frf.csv"); S = pd.read_csv(HERE / "kishi_46freq_frf_smoothed.csv")
F = pd.DataFrame(dict(freq_hz=B.freq_hz, gain_mm_per_mps=B.gain_disp_over_vel_mm_per_mps, phase_deg=B.phase_deg - 90, coherence_smoothed=S.coherence))
LO, HI = .10, .25
d = F[(F.freq_hz >= LO - 1e-9) & (F.freq_hz <= HI + 1e-9)]
f = d.freq_hz.values; s = 2j * np.pi * f
H = d.gain_mm_per_mps.values * np.exp(1j * np.radians(d.phase_deg.values))
g2 = d.coherence_smoothed.values; w = g2 / (1 - g2)
MODELS = {
 "1次遅れ+むだ時間": (lambda p, s: p[0] * np.exp(-s * p[2]) / (1 + s * p[1]), [60, 2, .5], ([0, .01, 0], [1e3, 60, 10]), ["K", "T[s]", "τ[s]"]),
 "2次遅れ+むだ時間": (lambda p, s: p[0] * (2*np.pi*p[1])**2 * np.exp(-s * p[3]) / (s**2 + 2 * p[2] * 2*np.pi*p[1] * s + (2*np.pi*p[1])**2), [60, .2, .7, .5], ([0, .02, .05, 0], [1e3, 2, 5, 10]), ["K", "f0[Hz]", "ζ", "τ[s]"]),
}
res = {}
for nm, (G, p0, bd, names) in MODELS.items():
    def r(p):
        e = np.sqrt(w) * (H - G(p, s)); return np.r_[e.real, e.imag]
    best = None
    for k in range(30):
        x0 = np.array(p0) * np.exp(np.random.default_rng(k).normal(0, .5, len(p0))) if k else np.array(p0, float)
        x0 = np.clip(x0, np.array(bd[0]) + 1e-6, np.array(bd[1]) - 1e-6)
        o = least_squares(r, x0, bounds=bd)
        if best is None or o.cost < best.cost: best = o
    J = 2 * best.cost; n = 2 * len(f); k = len(p0); aic = n * np.log(J / n) + 2 * k
    res[nm] = (best.x, J, aic, G); print(nm, dict(zip(names, best.x.round(3))), f"J={J:.2f} AIC={aic:.1f}")
ff = np.linspace(.05, .5, 300); ss = 2j * np.pi * ff
fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
ax[0].plot(F.freq_hz, F.gain_mm_per_mps, "o", c="tab:red", alpha=.3); ax[1].plot(F.freq_hz, F.phase_deg, "o", c="tab:red", alpha=.3)
ax[0].plot(f, abs(H), "ro", label="FRF(ビンごと, フィット区間)"); ax[1].plot(f, np.degrees(np.angle(H)), "ro")
for (nm, (x, J, aic, G)), c in zip(res.items(), ("tab:blue", "tab:green")):
    Gv = G(x, ss); ax[0].plot(ff, abs(Gv), c=c, label=f"{nm} (J={J:.1f})"); ax[1].plot(ff, np.degrees(np.angle(Gv)), c=c)
for a in ax: a.axvspan(LO, HI, color="orange", alpha=.1); a.grid(alpha=.3)
ax[0].set_ylabel("ゲイン [mm/(m/s)]"); ax[1].set_ylabel("位相 [deg]"); ax[1].set_xlabel("周波数 [Hz]"); ax[1].set_ylim(-200, 200); ax[0].legend(fontsize=8)
ax[0].set_title(f"kishi COM FRFの伝達関数フィット({LO}-{HI} Hz)\n最小化: J=Σ w|H−G|², w=γ²/(1−γ²)", fontsize=10)
plt.tight_layout(); plt.savefig(HERE / "kishi_46freq_com_fit.png", dpi=140)
