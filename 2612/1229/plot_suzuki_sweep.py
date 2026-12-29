"""suzuki_ta 0.1-0.5 Hz sweep (20 cm/s, 5周期, up) 10試行: 1試行1段、重ねずに表示。
列: COP前後方向の波形(灰線=刺激速度の目安) / COP FFT / 頭部前後加速度の波形 / 頭部加速度FFT。
FFTは刺激区間(0〜130 s)のみ。点線以降は刺激終了後(切り捨て)。"""
import io, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parent
SAVED = HERE.parents[1] / "research_sync/recordings/saved"
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
FS, TSTIM = 100.0, 130.0
SOS = butter(4, 10.0, fs=FS, output="sos")

def load(n):
    d = SAVED / f"20261221_suzuki_ta_pilot_ap_0.1_0.5hz_sweep_20cm_s_5cycles_up_{n:03d}"
    c = pd.read_csv(next(d.glob("*combalance.csv"))); q = pd.read_csv(next(d.glob("*quest.csv")))
    p = json.loads(next(d.glob("*metadata.json")).read_text(encoding="utf-8-sig"))["device_parameters"]
    t0, t1 = q.pc_mapped_time_s.iloc[0], q.pc_mapped_time_s.iloc[-1]
    c = c[(c.pc_estimated_sample_time_s >= t0) & (c.pc_estimated_sample_time_s <= t1)]
    t = c.pc_estimated_sample_time_s.to_numpy() - t0
    cop = -c.sensor_Mx_Nm.to_numpy() / c.sensor_Fz_N.to_numpy() * 1000
    ar = ["G2", "G4", "G8", "G16"].index(p["AccelRange"])
    sc = np.array(p["AccelPrf"]["values"]).reshape(2, 3, 4)[1, 2, ar]; ze = np.array(p["AccelZero"]["values"]).reshape(2, 3, 4)[1, 2, ar]
    acc = (c.external_imu_count_2.to_numpy() - ze) * sc * 9.80665 * 1000
    return t, cop, acc, q.pc_mapped_time_s.to_numpy() - t0, q.ap_velocity_m_s.to_numpy()

def spec(x, detrend=False):
    tt = np.arange(len(x)) / FS
    x = x - (np.polyval(np.polyfit(tt, x, 1), tt) if detrend else x.mean()); w = np.hanning(len(x))
    return np.fft.rfftfreq(len(x), 1 / FS), np.abs(np.fft.rfft(x * w)) * 2 / w.sum()

data = [load(n) for n in range(1, 11)]
fig, ax = plt.subplots(10, 4, figsize=(18, 28))
cop_top, acc_top, accw = 0, 0, []
for i, (t, cop, acc, ts, vs) in enumerate(data):
    k = t <= TSTIM; cm = cop[k].mean(); am = acc[k].mean()
    a0, a1, a2, a3 = ax[i]
    a0.plot(t, cop - cm, color="0.15", lw=.9); a0.plot(ts, vs * 100, color="0.5", alpha=.5, lw=.8)   # 刺激速度 ±20 cm/s を ±20 mm 相当の目安で
    f, sp = spec(cop[k]); a1.plot(f, sp, color="#1f5fa8", lw=1); cop_top = max(cop_top, sp[f > .02].max())
    raw = acc - am; lp = sosfiltfilt(SOS, raw)
    a2.plot(t, raw, color="#e0301e", lw=.4, alpha=.3); a2.plot(t, lp, color="#e0301e", lw=1); accw.append(lp[k])
    f, sp = spec(acc[k], detrend=True); a3.plot(f, sp, color="#e0301e", lw=1); acc_top = max(acc_top, sp[f >= .1].max())
    for a in (a0, a2): a.axvline(TSTIM, color="k", ls=":", lw=1); a.axvspan(TSTIM, t.max(), color="k", alpha=.05); a.set_xlabel("時間 [s]", fontsize=8)
    for a in (a1, a3): a.axvspan(.1, .5, color="g", alpha=.08); a.set_xlim(0, 1); a.set_xlabel("周波数 [Hz]", fontsize=8)
    a0.text(.01, .94, f"試行{i+1}", transform=a0.transAxes, va="top", fontsize=9)
lo, hi = zip(*[np.percentile(w, [.5, 99.5]) for w in accw]); m = .15 * (max(hi) - min(lo))
for i in range(10):
    ax[i, 0].set_ylim(-45, 45); ax[i, 1].set_ylim(0, cop_top * 1.1); ax[i, 2].set_ylim(min(lo) - m, max(hi) + m); ax[i, 3].set_ylim(0, acc_top * 1.1)
    ax[i, 0].set_ylabel("COP前後方向 [mm]", fontsize=9); ax[i, 1].set_ylabel("FFT振幅 [mm]", fontsize=9)
    ax[i, 2].set_ylabel("頭部前後加速度 [mm/s²]", fontsize=9); ax[i, 3].set_ylabel("FFT振幅 [mm/s²]", fontsize=9)
for j, tt in enumerate(("COP前後方向 波形(灰線=刺激速度の目安)", "COP前後方向 FFT(0〜130 s, 緑帯=0.1〜0.5 Hz)", "頭部前後加速度 波形(生(薄)+10 Hz LP)", "頭部前後加速度 FFT(0〜130 s, 線形トレンド除去)")):
    ax[0, j].set_title(tt, fontsize=10)
for a in ax.flat: a.grid(alpha=.3); a.tick_params(labelsize=8)
fig.suptitle("suzuki_ta  0.1〜0.5 Hz sweep(20 cm/s, 5周期, up)  10試行  試行別", fontsize=15, y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.savefig(HERE / "suzuki_ta_sweep_trials.png", dpi=110)
for i, (t, cop, acc, ts, vs) in enumerate(data):
    k = t <= TSTIM; f, sp = spec(cop[k]); m_ = (f >= .1) & (f <= .5)
    print(f"試行{i+1}: COP SD={cop[k].std():.2f} mm, 0.1-0.5Hz最大 {f[m_][sp[m_].argmax()]:.2f} Hz ({sp[m_].max():.2f} mm), 頭部加速度RMS={acc[k].std():.0f} mm/s²")
