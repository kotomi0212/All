import matplotlib; matplotlib.rcParams["svg.fonttype"] = "none"
"""RQ4: H_vis から 映像固定→空間固定 の伝達関数 G を構成できるか。kishi 12/30。
モデル: 視覚FB  x = x_h / (1 + C(s) H_vis(s)) → G(s) = 1/(1 + C H_vis)  (x_h=映像固定のCOP, x=空間固定のCOP)。
H_vis は実験2の複素FRF(100 s窓, ±0.03 Hz平滑化)。実験1のR(f)(ドリフト除去, 1/3オクターブ帯域RMS, 空間/映像)の |G| を再現できるか。
フィット区間 Ω2=0.10-0.25 Hz (実験2で決めた帯域)。検証区間(区間外) 0.25-0.50 Hz。 最小化: J = Σ_k [ln R_k − ln|G(j2πf_k)|]²
比較モデル: S0=定数比 c (Hを使わない), C=K, C=K·s, C=K·e^{-sτ}。ブートストラップ: 実験1(各5試行)と実験2(5試行)をそれぞれ復元抽出 ×500。"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from scipy.signal import butter, sosfiltfilt
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; ALL = HERE.parents[1]
sys.path.insert(0, str(ALL / "2612/1228")); sys.path.insert(0, str(ALL / "2611/261130")); sys.path.insert(0, str(ALL / "2611/1211_seguchi_repeats"))
import plot_ito_mura_cop_overlay as C
from plot_grid_ap_com import read_signals, source_file
C.DATE["kishi"] = "20261230"
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
FS = 100.0; SOS = butter(4, .05, btype="low", fs=FS, output="sos")
HL = [(n, "dots_head_locked") for n in ("002", "003", "006", "007", "010")]; WL = [(n, "dots_world_locked") for n in ("001", "004", "005", "008", "009")]
cen = np.round(np.arange(.06, .5001, .01), 2)
def bands(x):
    x = x - x.mean(); y = x - sosfiltfilt(SOS, x); w = np.hanning(len(y)); f = np.fft.rfftfreq(len(y), 1 / FS); a = np.abs(np.fft.rfft(y * w)) * 2 / w.sum()
    return np.log([np.sqrt(np.mean(a[(f >= c * 2 ** (-1 / 6)) & (f <= c * 2 ** (1 / 6))] ** 2)) for c in cen])
LH = np.array([bands(C.load("kishi", n, k)) for n, k in HL]); LW = np.array([bands(C.load("kishi", n, k)) for n, k in WL])
# 実験2
N = 10000; t = np.arange(N) / FS; fr = np.fft.rfftfreq(N, 1 / FS); Kb = np.arange(5, 51); fH = fr[Kb]; M = 3; kk = np.arange(5 - M, 50 + M + 1); U, Y = [], []
for d in sorted((ALL / "research_sync/recordings/saved").glob("20261230_kishi_100s_bandlimited_005_05hz_equal_velocity_30cm_*")):
    meta = json.loads(next(d.glob("*metadata.json")).read_text(encoding="utf-8-sig"))
    if meta["termination"] != "complete": continue
    ct, _, el, vel, *_ = read_signals(d, meta); b = pd.read_csv(source_file(d, "combalance.csv")); cop = (b.sensor_Mx_Nm / b.sensor_Fz_N).to_numpy() * 1000
    u = np.interp(t, el, vel, left=0, right=0); y = np.interp(t, ct, cop); y = y - np.polyval(np.polyfit(t, y, 1), t); U.append(np.fft.rfft(u)); Y.append(np.fft.rfft(y))
U, Y = np.array(U), np.array(Y)
def sm(x): return np.convolve(x, np.ones(2 * M + 1), "valid")
def Hest(idx): u, y = U[idx][:, kk], Y[idx][:, kk]; return sm((y * u.conj()).sum(0)) / sm((abs(u) ** 2).sum(0))   # 0.05-0.50 Hz
def Hon(H): return np.interp(cen, fH, H.real) + 1j * np.interp(cen, fH, H.imag)   # cen(0.06-0.50)へ
FIT = (cen >= .10 - 1e-9) & (cen <= .25 + 1e-9); VAL = (cen > .25 + 1e-9)
MOD = {"定数比 c (Hなし)": (lambda p, s, H: p[0] + 0 * s, [.8], ([.05], [3]), 1),
       "C=K": (lambda p, s, H: 1 / (1 + p[0] * H), [-.01], ([-5], [5]), 1),
       "C=K·s": (lambda p, s, H: 1 / (1 + p[0] * s * H), [.01], ([-5], [5]), 1),
       "C=K·e^{-sτ}": (lambda p, s, H: 1 / (1 + p[0] * np.exp(-s * p[1]) * H), [-.01, 1.], ([-5, 0], [5, 5]), 2)}
def fit(lr, H, key, mask):
    G, p0, bd, k = MOD[key]; s = 2j * np.pi * cen
    def r(p): return (lr - np.log(abs(G(p, s, H))))[mask]
    best = None
    for K0 in (-.1, -.03, -.01, .01, .03, .1):
        for t0 in ((0, .5, 1.5, 3) if k == 2 else (0,)):
            x0 = np.array([K0, t0][:k], float) * (.3 if key == "C=K·s" else 1)
            if key == "定数比 c (Hなし)": x0 = np.array([.8])
            x0 = np.clip(x0, np.array(bd[0]) + 1e-6, np.array(bd[1]) - 1e-6); o = least_squares(r, x0, bounds=bd)
            if best is None or o.cost < best.cost: best = o
    return best.x, 2 * best.cost
lr0 = LW.mean(0) - LH.mean(0); H0 = Hon(Hest(np.arange(len(U))))
print("フィット区間", cen[FIT][[0, -1]], f"{FIT.sum()}点; 検証区間 0.26-0.50 Hz {VAL.sum()}点")
res = {}
for key in MOD:
    x, J = fit(lr0, H0, key, FIT); G = MOD[key][0](x, 2j * np.pi * cen, H0); ev = np.sqrt(np.mean((lr0 - np.log(abs(G)))[VAL] ** 2)); ef = np.sqrt(J / FIT.sum()); k = MOD[key][3]
    aic = FIT.sum() * np.log(J / FIT.sum()) + 2 * k; res[key] = (x, J, G, ev); print(f"{key}: p={np.round(x,4)} J={J:.3f} 区間内RMS誤差 {ef:.3f} AIC={aic:.1f} | 検証区間RMS誤差 {ev:.3f} [ln]")
print("基準: S=1(制御なし)の区間内J=%.3f, 検証RMS %.3f" % ((lr0[FIT] ** 2).sum(), np.sqrt(np.mean(lr0[VAL] ** 2))))
# ブートストラップ (C=K·s が最良かを見る前に全モデルで回す: K のみ)
rng = np.random.default_rng(0); B = 500; best_key = min(("C=K", "C=K·s", "C=K·e^{-sτ}"), key=lambda k: res[k][1]); print("フィット区間で最良のFBモデル:", best_key)
Ks, Gs, Js = [], [], []
for _ in range(B):
    ih, iw, ie = rng.integers(0, 5, 5), rng.integers(0, 5, 5), rng.integers(0, len(U), len(U))
    lr = LW[iw].mean(0) - LH[ih].mean(0); Hb = Hon(Hest(ie)); x, J = fit(lr, Hb, best_key, FIT); Ks.append(x); Gs.append(abs(MOD[best_key][0](x, 2j * np.pi * cen, Hb))); Js.append(J)
Ks = np.array(Ks); lo, hi = np.percentile(Ks, [2.5, 97.5], axis=0); Gs = np.array(Gs); glo, ghi = np.percentile(Gs, [2.5, 97.5], axis=0)
print(f"ブートストラップ({B}回) {best_key}: パラメータ 95%区間", np.round(lo, 4), np.round(hi, 4), " 中央値", np.round(np.median(Ks, axis=0), 4))
sd = np.exp(np.sqrt((LW.var(0, ddof=1) + LH.var(0, ddof=1)) / 5)); se = np.sqrt(LW.var(0, ddof=1) / 5 + LH.var(0, ddof=1) / 5)
pd.DataFrame(dict(freq_hz=cen, R=np.exp(lr0), R_lo95=np.exp(lr0 - 2.3 * se), R_hi95=np.exp(lr0 + 2.3 * se), **{f"G_{k}": abs(v[2]) for k, v in res.items()})).to_csv(HERE / "exp2_rq4.csv", index=False)
fig, ax = plt.subplots(figsize=(10, 5.5))
ax.fill_between(cen, np.exp(lr0 - 2.3 * se), np.exp(lr0 + 2.3 * se), color="tab:green", alpha=.15, label="R(f) 95%区間(t, df≈4)"); ax.plot(cen, np.exp(lr0), c="tab:green", lw=2, label="実験1 R(f)=空間固定/映像固定")
ax.fill_between(cen, glo, ghi, color="tab:blue", alpha=.18, label=f"|G| 95%区間(ブートストラップ, {best_key})")
for (key, (x, J, G, ev)), c in zip(list(res.items()), ("gray", "tab:blue", "tab:red", "tab:purple")): ax.plot(cen, abs(G), c=c, lw=1.6 if key == best_key else 1, ls="-" if key != "定数比 c (Hなし)" else ":", label=f"{key}: J={J:.2f}, 検証RMS={ev:.2f}")
ax.axhline(1, c="k", lw=.6); ax.axvspan(.10, .25, color="orange", alpha=.12); ax.set_xlim(.05, .5); ax.set_ylim(0, 2); ax.grid(alpha=.3); ax.set_xlabel("周波数 [Hz]"); ax.set_ylabel("振幅比 |G(jω)| / R(f)"); ax.legend(fontsize=7, loc="upper right")
ax.set_title("RQ4 視覚FBモデル G=1/(1+C·H_vis) による 映像固定→空間固定 の再現(橙=フィット区間 Ω2 0.10–0.25 Hz)  最小化: J=Σ[ln R − ln|G|]²", fontsize=9)
plt.tight_layout(); plt.savefig(HERE / "exp2_rq4.png", dpi=140); plt.savefig(HERE / "exp2_rq4.svg", format="svg")
