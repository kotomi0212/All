"""kishi 12/30 46周波数刺激: 5試行平均COP(前後) / 刺激(VR速度) のFRF。
100 s窓FFT(0.01 Hz刻み, 各ビン=刺激成分)。平均COPのスペクトル Ym と刺激 U から H=Ym/U。
コヒーレンスは各試行のクロススペクトル(±M ビン平滑)から。"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ALL = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ALL / "2611/261130")); sys.path.insert(0, str(ALL / "2611/1211_seguchi_repeats"))
from plot_grid_ap_com import read_signals, source_file
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
SAVED = ALL / "research_sync/recordings/saved"; FS = 100; N = 100 * FS
t = np.arange(N) / FS; fr = np.fft.rfftfreq(N, 1 / FS); K = np.arange(5, 51); f = fr[K]
U, Y, names = [], [], []
for d in sorted(SAVED.glob("20261230_kishi_100s_bandlimited_005_05hz_equal_velocity_30cm_*")):
    meta = json.loads(next(d.glob("*metadata.json")).read_text(encoding="utf-8-sig"))
    if meta["termination"] != "complete": continue
    ct, _, el, vel, *_ = read_signals(d, meta)
    b = pd.read_csv(source_file(d, "combalance.csv")); cop = (b.sensor_Mx_Nm / b.sensor_Fz_N).to_numpy() * 1000   # mm
    u = np.interp(t, el, vel, left=0, right=0); y = np.interp(t, ct, cop); y = y - np.polyval(np.polyfit(t, y, 1), t)
    U.append(np.fft.rfft(u)); Y.append(np.fft.rfft(y)); names.append(d.name[-3:])
U, Y = np.array(U), np.array(Y); n = len(U); print("試行:", names)
Ym = Y.mean(0); H = Ym[K] / U[0][K]                                        # 平均COP / VR速度 [mm/(m/s)]
Hd = H * 2j * np.pi * f                                                     # COP / VR変位換算 = COP/(速度/jω) 無次元[mm/m]
M = 3; kk = np.arange(5 - M, 50 + M + 1)
def sm(x): return np.convolve(x, np.ones(2 * M + 1), "valid")
Sxy = sm((Y[:, kk] * U[:, kk].conj()).sum(0)); Sxx = sm((abs(U[:, kk]) ** 2).sum(0)); Syy = sm((abs(Y[:, kk]) ** 2).sum(0))
Hs = Sxy / Sxx; coh = abs(Sxy) ** 2 / (Sxx * Syy)
pd.DataFrame(dict(freq_hz=f, gain_mm_per_mps=abs(H), phase_deg=np.degrees(np.angle(H)), gain_smoothed=abs(Hs),
    phase_smoothed_deg=np.degrees(np.angle(Hs)), coherence_smoothed=coh)).to_csv(HERE / "kishi_46freq_cop_frf.csv", index=False)
fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
ax[0].plot(f, abs(H), color="tab:red", lw=1, alpha=.6, label="平均COPのFRF(ビンごと)"); ax[0].plot(f, abs(Hs), "k", lw=2, label=f"平滑化(±{M*.01:.2f} Hz)")
ax[0].set_ylabel("ゲイン |COP / VR速度| [mm/(m/s)]"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3, which="both")
ax[1].plot(f, np.degrees(np.angle(H)), color="tab:red", lw=1, alpha=.6); ax[1].plot(f, np.degrees(np.angle(Hs)), "k", lw=2)
ax[1].axhline(0, c="gray", lw=.5); ax[1].set_ylabel("位相 [deg]"); ax[1].grid(alpha=.3)
ax[2].plot(f, coh, "k", lw=2); ax[2].axhline(1 / (n * (2 * M + 1)), c="gray", ls="--", lw=.8, label="ノイズのみの期待水準(≈1/自由度)")
ax[2].set_ylim(0, 1); ax[2].set_ylabel("コヒーレンス"); ax[2].set_xlabel("周波数 [Hz]"); ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)
ax[0].set_title(f"kishi 12/30 FRF: 出力=前後COP({n}試行平均), 入力=VR速度")
plt.tight_layout(); plt.savefig(HERE / "kishi_46freq_cop_frf.png", dpi=150)
print("帯域別(平滑化): gain[mm/(m/s)] coh")
for lo, hi in [(.05, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .5)]:
    s = (f >= lo) & (f <= hi); print(f"  {lo}-{hi}Hz {np.exp(np.log(abs(Hs[s])).mean()):.1f}  {coh[s].mean():.2f}")
print("coherence max %.2f at %.2f Hz; noise level %.3f" % (coh.max(), f[coh.argmax()], 1 / (n * (2 * M + 1))))
