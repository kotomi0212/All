"""視覚フィードバックモデル: 頭部固定のCOP x_h に、視覚制御器 C をつけたときの空間固定COPを予測し、実測の振幅比にフィットする。
  x = x_h + H(s) u,  u = -C(s) x  →  x = x_h / (1 + C H)   (感度関数 S = 1/(1+C H))
H(s): 46周波数FRF(平滑化, 入力=VR速度[m/s], 出力=COP[mm]) を周波数ごとに複素補間。 C: 単位 (m/s)/mm。
実測: 空間固定/頭部固定のCOP振幅比(1/3oct帯域RMS, kishi_cop_ratio_vs_frf.csv)。
最小化: J = Σ_k [ln r_k − ln|S(j2πf_k)|]² (帯域ごと等重み, フィット区間のみ)"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
HERE = Path(__file__).resolve().parent
F = pd.read_csv(HERE / "kishi_46freq_cop_frf.csv"); R = pd.read_csv(HERE / "kishi_cop_ratio_vs_frf.csv")
Hs = F.gain_smoothed.values * np.exp(1j * np.radians(F.phase_smoothed_deg.values))
def Hf(f):  # 複素補間(実部・虚部)
    return np.interp(f, F.freq_hz, Hs.real) + 1j * np.interp(f, F.freq_hz, Hs.imag)
LO, HI = .10, .30
sel = (R.f >= LO) & (R.f <= HI); f = R.f.values; lr = np.log(R.ratio.values)
MODELS = {
 "C=K (位置比例)": (lambda p, s: p[0] + 0 * s, [.01], 1),
 "C=K·s (速度比例)": (lambda p, s: p[0] * s, [.01], 1),
 "C=K·e^{-sτ}": (lambda p, s: p[0] * np.exp(-s * p[1]), [.01, 1.], 2),
}
out = {}
for nm, (C, p0, k) in MODELS.items():
    def r(p): return (lr - np.log(abs(1 / (1 + C(p, 2j * np.pi * f) * Hf(f)))))[sel]
    best = None
    for K0 in (-.1, -.03, -.01, .01, .03, .1):
        for t in ((0, .5, 1, 2, 4) if k == 2 else (0,)):
            x0 = np.array([K0, t][:k], float)
            if nm.startswith("C=K·s"): x0[0] *= .3
            o = least_squares(r, x0, bounds=([-5] + [0] * (k - 1), [5] + [10] * (k - 1)))
            if best is None or o.cost < best.cost: best = o
    J = 2 * best.cost; out[nm] = (best.x, J, C)
    print(f"{nm}: p={best.x.round(4)} J={J:.3f} (RMS誤差 {np.sqrt(J/sel.sum()):.3f} [ln]=±{(np.exp(np.sqrt(J/sel.sum()))-1)*100:.0f}%)")
print("ゼロ制御(S=1)のJ =", round(float((lr[sel] ** 2).sum()), 3))
ff = np.geomspace(.05, .5, 300)
fig, ax = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
ax[0].errorbar(R.f, R.ratio, fmt="ko", label="実測 振幅比(空間固定/頭部固定)"); ax[0].axhline(1, c="gray", lw=.8)
for (nm, (x, J, C)), c in zip(out.items(), ("tab:blue", "tab:green", "tab:red")):
    S = 1 / (1 + C(x, 2j * np.pi * ff) * Hf(ff)); ax[0].plot(ff, abs(S), c=c, label=f"{nm}: p={np.round(x,3)}, J={J:.2f}")
ax[0].set_ylabel("|S| = |1/(1+C·H)|"); ax[0].legend(fontsize=7); ax[0].set_ylim(0, 2)
ax[1].plot(f, abs(Hf(f)), "k-o"); ax[1].set_ylabel("|H| [mm/(m/s)]"); ax[1].set_xlabel("周波数 [Hz]")
for a in ax: a.axvspan(LO, HI, color="orange", alpha=.1); a.grid(alpha=.3); a.set_xscale("log")
ax[0].set_title(f"視覚FBモデル x=x_h/(1+C·H) を空間固定の振幅比へフィット({LO}-{HI} Hz)\n最小化 J=Σ[ln r−ln|S|]²", fontsize=10)
plt.tight_layout(); plt.savefig(HERE / "kishi_cop_visual_controller.png", dpi=140)
