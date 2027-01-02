"""kishi 12/30 46周波数刺激: 5試行の波形平均に対するFRF(ゲイン・位相)とコヒーレンス。入力=VR速度(全試行共通), 出力=(a)前後COP変位[mm] (b)前後頭部加速度[mm/s²]。
区間 5-95 s, 20 s窓(ハン窓, 50%重なり)のWelch法 → 8セグメント, 0.05 Hz刻み。013(途中終了)は除外。
H = Puy/Puu。位相は出力の入力に対する位相(正=出力が進み)。ノイズ期待値 1/8, 95%信頼限界 1-0.05^(1/7)。"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import signal
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ALL = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ALL / "2611/261130")); sys.path.insert(0, str(ALL / "2611/1211_seguchi_repeats"))
from plot_grid_ap_com import read_signals, source_file
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
T = np.arange(5, 95, .01); FS = 100; NP = 2000; NO = 1000; rows = []
for d in sorted((ALL / "research_sync/recordings/saved").glob("20261230_kishi_100s_bandlimited_005_05hz_equal_velocity_30cm_*")):
    meta = json.loads(next(d.glob("*metadata.json")).read_text(encoding="utf-8-sig"))
    if meta["termination"] != "complete": continue
    ct, _, el, vel, *_ = read_signals(d, meta); b = pd.read_csv(source_file(d, "combalance.csv"))
    p = meta["device_parameters"]; ar = ["G2", "G4", "G8", "G16"].index(p["AccelRange"])
    scale = np.array(p["AccelPrf"]["values"]).reshape(2, 3, 4)[1, 2, ar]; zero = np.array(p["AccelZero"]["values"]).reshape(2, 3, 4)[1, 2, ar]
    rows.append((np.interp(T, el, vel), np.interp(T, ct, (b.sensor_Mx_Nm / b.sensor_Fz_N).to_numpy() * 1000),
                 np.interp(T, ct, (b.external_imu_count_2.to_numpy() - zero) * scale * 9.80665 * 1000)))
kw = dict(fs=FS, window="hann", nperseg=NP, noverlap=NO, detrend="constant")
u = rows[0][0]; out = {"COP変位": (np.mean([r[1] for r in rows], 0), "mm", "tab:red"), "頭部加速度": (np.mean([r[2] for r in rows], 0), "mm/s²", "tab:blue")}
K = (len(T) - NP) // (NP - NO) + 1; CL = 1 - .05 ** (1 / (K - 1)); res = {}
for k, (y, *_ ) in out.items():
    f, Pu = signal.welch(u, **kw); _, Py = signal.welch(y, **kw); _, Puy = signal.csd(u, y, **kw)
    res[k] = (abs(Puy) ** 2 / (Pu * Py), Puy / Pu)
m = (f > 0) & (f <= 1.0)
pd.DataFrame(dict(freq_hz=f, **{f"{k}_{n}": v for k, (c, H) in res.items() for n, v in [("coh", c), ("gain", abs(H)), ("phase_deg", np.degrees(np.angle(H)))]})).to_csv(HERE / "kishi_46freq_meanwave_frf_coh.csv", index=False)
fig, ax = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
for j, (k, (_, unit, c)) in enumerate(out.items()):
    coh, H = res[k]; ok = m & (coh > CL)
    ax[0, j].semilogy(f[m], abs(H)[m], "-o", c="lightgray", ms=4); ax[0, j].semilogy(f[ok], abs(H)[ok], "o", c=c, ms=5)
    ax[1, j].plot(f[m], np.degrees(np.angle(H))[m], "-o", c="lightgray", ms=4); ax[1, j].plot(f[ok], np.degrees(np.angle(H))[ok], "o", c=c, ms=5)
    ax[2, j].plot(f[m], coh[m], "k-o", ms=4); ax[2, j].axhline(1 / K, c="gray", ls="--", lw=.8, label=f"ノイズ期待値≈1/{K}"); ax[2, j].axhline(CL, c="tab:red", ls=":", lw=.9, label=f"95%信頼限界 {CL:.2f}")
    ax[0, j].set_title(f"{k}(5試行波形平均)"); ax[0, j].set_ylabel(f"ゲイン [{unit}/(m/s)]"); ax[1, j].set_ylabel("位相 [deg]"); ax[2, j].set_ylabel("コヒーレンス"); ax[2, j].set_ylim(0, 1); ax[2, j].set_xlabel("周波数 [Hz]")
    ax[2, j].legend(fontsize=7)
    for a in ax[:, j]: a.axvspan(.05, .5, color="orange", alpha=.08); a.grid(alpha=.3)
fig.suptitle("kishi 12/30 入力=VR速度 → 5試行平均波形のFRFとコヒーレンス(20 s窓, 5–95 s; 色付き点=コヒーレンス>95%信頼限界)", fontsize=10)
plt.tight_layout(); plt.savefig(HERE / "kishi_46freq_meanwave_frf_coh.png", dpi=140)
print("K=", K, "CL=%.3f" % CL)
for k in res:
    c, H = res[k]; print(k, "有意ビン(0.05-0.5Hz):", [f"{x:.2f}" for x in f[(f >= .05) & (f <= .5) & (c > CL)]])
    for lo, hi in [(.05, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .5), (.6, 1.0)]:
        s = (f >= lo - 1e-9) & (f <= hi + 1e-9); print(f"  {lo}-{hi}Hz coh {c[s].mean():.2f} gain {abs(H[s]).mean():.1f} phase {np.degrees(np.angle(H[s])).mean():.0f}")
