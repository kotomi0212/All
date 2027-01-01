"""kishi 12/30 46周波数刺激(0.05-0.50Hz,0.01Hz刻み,速度成分一定,100s)のFRFと時間波形。
入力=Quest視覚(VR)速度, 出力=床反力推定COM(園部・井上式 read_signals)。完了5試行(013は途中終了で除外)。
FRF: 100 s窓のFFT(0.01Hz刻みの各ビンが刺激成分)。H=Y/U。COM変位/VR速度 と、COM速度/VR速度(無次元)。"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
ALL = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ALL / "2611/261130")); sys.path.insert(0, str(ALL / "2611/1211_seguchi_repeats"))
from plot_grid_ap_com import read_signals
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
SAVED = ALL / "research_sync/recordings/saved"; FS = 100; N = 100 * FS
folders = sorted(SAVED.glob("20261230_kishi_100s_bandlimited_005_05hz_equal_velocity_30cm_*"))
t = np.arange(N) / FS; fr = np.fft.rfftfreq(N, 1 / FS); K = np.arange(5, 51)   # bin k = 0.01k Hz
trials = []
for d in folders:
    meta = json.loads(next(d.glob("*metadata.json")).read_text(encoding="utf-8-sig"))
    if meta["termination"] != "complete": print("除外:", d.name[-3:], meta["termination"]); continue
    ct, com, el, vel, disp, *_ = read_signals(d, meta)
    u = np.interp(t, el, vel, left=0, right=0); y = np.interp(t, ct, com)
    y = y - np.polyval(np.polyfit(t, y, 1), t)
    trials.append(dict(name=d.name[-3:], u=u, y=y, U=np.fft.rfft(u), Y=np.fft.rfft(y)))
n = len(trials); print("使用試行:", [q["name"] for q in trials])
w = 2j * np.pi * fr[K]
Hd = np.array([q["Y"][K] / q["U"][K] for q in trials])                    # COM変位/VR速度 [m/(m/s)=s]
Hv = Hd * w                                                                # COM速度/VR速度(無次元)
Uall = np.array([q["U"][K] for q in trials]); Yall = np.array([q["Y"][K] for q in trials])
H1 = (Yall * Uall.conj()).sum(0) / (abs(Uall) ** 2).sum(0); H1v = H1 * w
coh = abs((Yall * Uall.conj()).sum(0)) ** 2 / ((abs(Uall) ** 2).sum(0) * (abs(Yall) ** 2).sum(0))
noise = np.array([np.median(abs(q["Y"][(fr >= .6) & (fr <= 1.0)]) ) for q in trials])   # 非刺激帯域の雑音目安
snr = abs(Yall) / noise[:, None]
pd.DataFrame(dict(freq_hz=fr[K], gain_vel_over_vel=abs(H1v), phase_deg=np.degrees(np.angle(H1v)),
    gain_disp_over_vel_mm_per_mps=1000 * abs(H1), coherence=coh, snr_median=np.median(snr, 0))).to_csv(HERE / "kishi_46freq_frf.csv", index=False)

# ---- FRF図
f = fr[K]; fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
for i, q in enumerate(trials):
    ax[0].plot(f, abs(Hv[i]), lw=.8, alpha=.5, label=f"試行{q['name']}"); ax[1].plot(f, np.degrees(np.angle(Hv[i])), lw=.8, alpha=.5)
ax[0].plot(f, abs(H1v), "k", lw=2, label="平均(H1)"); ax[1].plot(f, np.degrees(np.angle(H1v)), "k", lw=2)
ax[0].set_yscale("log"); ax[0].set_ylabel("ゲイン |COM速度 / VR速度|"); ax[0].legend(ncol=3, fontsize=8); ax[0].grid(alpha=.3, which="both")
ax[1].set_ylabel("位相 [deg]"); ax[1].axhline(0, c="gray", lw=.5); ax[1].grid(alpha=.3)
ax[2].plot(f, coh, "k", lw=1.5, label="試行間コヒーレンス"); ax[2].set_ylim(0, 1.02); ax[2].set_ylabel("コヒーレンス"); ax[2].set_xlabel("周波数 [Hz]"); ax[2].grid(alpha=.3)
a2 = ax[2].twinx(); a2.plot(f, np.median(snr, 0), c="tab:red", lw=1, label="SNR(中央値)"); a2.set_yscale("log"); a2.set_ylabel("SNR(COM振幅/非刺激帯域0.6-1Hz)", color="tab:red")
ax[0].set_title(f"kishi 12/30 46周波数刺激(速度一定 p-p30cm変位) FRF  n={n}  入力=VR速度, 出力=COM")
plt.tight_layout(); plt.savefig(HERE / "kishi_46freq_frf.png", dpi=150)

# ---- 時間波形: 刺激(速度)とCOM速度を重ねる (0.04-0.6Hz零位相バンドパス)
sos = butter(4, [.04, .6], "bandpass", fs=FS, output="sos")
def comv(y): return np.gradient(sosfiltfilt(sos, y), 1 / FS)
fig, ax = plt.subplots(n + 1, 1, figsize=(13, 2.3 * (n + 1)), sharex=True)
u0 = trials[0]["u"]; yv = np.array([comv(q["y"]) for q in trials])
for r, (lab, yy) in enumerate([("平均", yv.mean(0))] + [(f"試行{q['name']}", yv[i]) for i, q in enumerate(trials)]):
    ax[r].plot(t, u0 if r == 0 else trials[r - 1]["u"], "k", lw=1, label="刺激(VR速度)")
    ax[r].plot(t, yy, "tab:red", lw=1, label="COM速度")
    ax[r].set_ylabel(f"{lab}\n[m/s]"); ax[r].grid(alpha=.3)
    if r == 0: ax[r].legend(loc="upper right", ncol=2, fontsize=8)
ax[-1].set_xlabel("時間 [s]"); ax[0].set_title("刺激(VR速度)とCOM速度の重ね描き(COM速度は0.04-0.6 Hz帯域で表示)")
plt.tight_layout(); plt.savefig(HERE / "kishi_46freq_waveforms.png", dpi=130)
print("p-p 刺激速度 %.3f m/s, COM速度(平均) %.3f m/s" % (np.ptp(u0), np.ptp(yv.mean(0))))
i = [0, 5, 10, 20, 30, 45]; print(pd.DataFrame(dict(f=f[i], gain=abs(H1v)[i], ph=np.degrees(np.angle(H1v))[i], coh=coh[i])).round(3).to_string())

# ---- 平滑化FRF(隣接±M ビンのクロス/パワースペクトルを試行横断で平均) + 拡大重ね描き
M = 3
kk = np.arange(5 - M, 50 + M + 1); UU = np.array([q["U"][kk] for q in trials]); YY = np.array([q["Y"][kk] for q in trials])
def sm(x): return np.convolve(x, np.ones(2 * M + 1), "valid")
Sxy = sm((YY * UU.conj()).sum(0)); Sxx = sm((abs(UU) ** 2).sum(0)); Syy = sm((abs(YY) ** 2).sum(0))
Hs = Sxy / Sxx * w; cohs = abs(Sxy) ** 2 / (Sxx * Syy)
fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
ax[0].semilogy(f, abs(Hs), "k", lw=2); ax[0].set_ylabel("ゲイン |COM速度 / VR速度|"); ax[0].grid(alpha=.3, which="both")
ax[1].plot(f, np.degrees(np.angle(Hs)), "k", lw=2); ax[1].axhline(0, c="gray", lw=.5); ax[1].set_ylabel("位相 [deg]"); ax[1].grid(alpha=.3)
ax[2].plot(f, cohs, "k", lw=2); ax[2].set_ylim(0, 1); ax[2].set_ylabel("コヒーレンス"); ax[2].set_xlabel("周波数 [Hz]"); ax[2].grid(alpha=.3)
ax[0].set_title(f"kishi 平滑化FRF(±{M}ビン=±{M*.01:.2f} Hz, {n}試行のクロススペクトル平均)")
plt.tight_layout(); plt.savefig(HERE / "kishi_46freq_frf_smoothed.png", dpi=150)
pd.DataFrame(dict(freq_hz=f, gain=abs(Hs), phase_deg=np.degrees(np.angle(Hs)), coherence=cohs)).to_csv(HERE / "kishi_46freq_frf_smoothed.csv", index=False)
fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
ym = yv.mean(0); g = np.std(u0) / np.std(ym)
for a_, (yy, lab) in zip(ax, [(ym, "試行平均"), (yv[0], f"試行{trials[0]['name']}")]):
    a_.plot(t, u0, "k", lw=1, label="刺激(VR速度)"); a_.plot(t, yy * (np.std(u0) / np.std(yy)), "tab:red", lw=1, label=f"COM速度(×{np.std(u0)/np.std(yy):.0f} に拡大)")
    a_.set_ylabel(f"{lab} [m/s]"); a_.grid(alpha=.3); a_.legend(loc="upper right", fontsize=8)
ax[-1].set_xlabel("時間 [s]"); ax[0].set_title("刺激(VR速度)とCOM速度(拡大表示, 形の対応を見る)")
plt.tight_layout(); plt.savefig(HERE / "kishi_46freq_waveforms_scaled.png", dpi=130)
cc = [np.corrcoef(u0, y)[0, 1] for y in (ym, *yv)]; print("刺激 vs COM速度 相関(平均,各試行):", np.round(cc, 3))
print("平滑化FRF: 帯域別 平均ゲイン/コヒーレンス")
for lo, hi in [(.05, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .5)]:
    s = (f >= lo) & (f <= hi); print(f"  {lo}-{hi}Hz gain {np.exp(np.log(abs(Hs[s])).mean()):.3f} coh {cohs[s].mean():.2f}")
