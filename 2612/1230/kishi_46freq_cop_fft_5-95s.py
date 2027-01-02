"""kishi 12/30 46周波数刺激: 試行ごとの前後COPのFFT振幅(~1 Hz)。ランプ区間(0-5 s, 95-100 s)を除いた 5-95 s のみを使用(窓関数なし=矩形窓)。013(途中終了)は除外。
COP=Mx/Fz[mm], 区間内の平均除去のみ。振幅は片側 2|X|/N。90 s → 0.0111 Hz刻み。"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ALL = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ALL / "2611/261130")); sys.path.insert(0, str(ALL / "2611/1211_seguchi_repeats"))
from plot_grid_ap_com import read_signals, source_file
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
T = np.arange(5, 95, .01); rows = []
for d in sorted((ALL / "research_sync/recordings/saved").glob("20261230_kishi_100s_bandlimited_005_05hz_equal_velocity_30cm_*")):
    meta = json.loads(next(d.glob("*metadata.json")).read_text(encoding="utf-8-sig"))
    if meta["termination"] != "complete": continue
    ct, _, el, vel, *_ = read_signals(d, meta); b = pd.read_csv(source_file(d, "combalance.csv"))
    cop = (b.sensor_Mx_Nm / b.sensor_Fz_N).to_numpy() * 1000
    x = np.interp(T, ct, cop); rows.append((d.name[-3:], x, np.interp(T, el, vel)))
W = np.ones(len(T)); f = np.fft.rfftfreq(len(T), .01); sel = (f > 0) & (f <= 1.0)
spec = {n: 2 * abs(np.fft.rfft((x - x.mean()) * W))[sel] / W.sum() for n, x, _ in rows}
U = 2 * abs(np.fft.rfft((rows[0][2] - rows[0][2].mean()) * W))[sel] / W.sum()
pd.DataFrame(dict(freq_hz=f[sel], stim_vel_m_s=U, **{f"cop_{n}_mm": v for n, v in spec.items()})).to_csv(HERE / "kishi_46freq_cop_fft_5-95s.csv", index=False)
fig, ax = plt.subplots(len(rows) + 1, 1, figsize=(10, 2.2 * (len(rows) + 1)), sharex=True)
ax[0].plot(f[sel], U * 1000, "k"); ax[0].set_ylabel("刺激(VR速度)\n[mm/s]"); ax[0].set_ylim(bottom=0)
top = max(v.max() for v in spec.values())
for a, (n, *_) in zip(ax[1:], rows):
    a.plot(f[sel], spec[n], color="tab:red"); a.set_ylabel(f"試行{n}\nCOP [mm]"); a.set_ylim(0, top * 1.05)
for a in ax: a.axvspan(.05, .5, color="orange", alpha=.08); a.grid(alpha=.3)
ax[0].set_title("kishi 12/30 試行ごとの前後COP FFT振幅(5-95 s, 矩形窓; 橙=刺激帯域 0.05–0.5 Hz)"); ax[-1].set_xlabel("周波数 [Hz]")
plt.tight_layout(); plt.savefig(HERE / "kishi_46freq_cop_fft_5-95s.png", dpi=130)
for n, v in spec.items():
    inb = (f[sel] >= .05) & (f[sel] <= .5); print(n, "帯域内RMS %.2f mm, 0.5-1Hz RMS %.2f mm, 最大 %.2f mm @ %.2f Hz" % (np.sqrt((v[inb]**2).sum()/2), np.sqrt((v[~inb & (f[sel]>.5)]**2).sum()/2), v.max(), f[sel][v.argmax()]))
