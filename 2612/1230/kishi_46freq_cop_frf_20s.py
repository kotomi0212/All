"""kishi 12/30 46周波数刺激: 5試行平均波形を出力としたFRF。20 s窓(ハン窓, 50%重なり)のWelch法でコヒーレンス。区間 5-100 s。入力=VR速度, 出力=前後COP。
試行ごと(8セグメント)と、5試行プール(セグメントのスペクトルを全試行で平均, 約40セグメント)。013(途中終了)は除外。
ノイズのみの期待値 ≈ 1/K (Kは独立セグメント数の目安)。"""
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
T = np.arange(5, 100, .01); FS = 100; NP = 2000; NO = 1000; rows = []
for d in sorted((ALL / "research_sync/recordings/saved").glob("20261230_kishi_100s_bandlimited_005_05hz_equal_velocity_30cm_*")):
    meta = json.loads(next(d.glob("*metadata.json")).read_text(encoding="utf-8-sig"))
    if meta["termination"] != "complete": continue
    ct, _, el, vel, *_ = read_signals(d, meta); b = pd.read_csv(source_file(d, "combalance.csv"))
    cop = np.interp(T, ct, (b.sensor_Mx_Nm / b.sensor_Fz_N).to_numpy() * 1000)
    rows.append((d.name[-3:], np.interp(T, el, vel), cop))
kw = dict(fs=FS, window="hann", nperseg=NP, noverlap=NO, detrend="constant")
um = np.mean([r[1] for r in rows], axis=0); ym = np.mean([r[2] for r in rows], axis=0)
f, Puu = signal.welch(um, **kw); _, Pyy = signal.welch(ym, **kw); _, Puy = signal.csd(um, ym, **kw)
H = Puy / Puu; coh = abs(Puy) ** 2 / (Puu * Pyy); m = (f >= .05) & (f <= .5 + 1e-9)
K1 = (len(T) - NP) // (NP - NO) + 1
pd.DataFrame(dict(freq_hz=f[m], gain_mm_per_mps=abs(H[m]), phase_deg=np.degrees(np.angle(H[m])), coherence=coh[m])).to_csv(HERE / "kishi_46freq_cop_frf_20s.csv", index=False)
P = pd.read_csv(HERE / "kishi_46freq_cop_frf.csv")
fig, ax = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
ax[0].plot(P.freq_hz, P.gain_smoothed, c="gray", lw=1.5, label="参考: 100 s窓+±0.03 Hz平滑化(平均COP)"); ax[0].plot(f[m], abs(H[m]), "b-s", label="20 s窓(平均波形を出力)")
ax[1].plot(P.freq_hz, P.phase_smoothed_deg, c="gray", lw=1.5); ax[1].plot(f[m], np.degrees(np.angle(H[m])), "b-s"); ax[1].axhline(0, c="gray", lw=.5)
ax[2].plot(P.freq_hz, P.coherence_smoothed, c="gray", lw=1.5); ax[2].plot(f[m], coh[m], "b-s"); ax[2].axhline(1 / K1, c="lightblue", ls=":", label=f"ノイズ期待値≈1/{K1}")
ax[0].set_ylabel("ゲイン [mm/(m/s)]"); ax[1].set_ylabel("位相 [deg]"); ax[2].set_ylabel("コヒーレンス"); ax[2].set_xlabel("周波数 [Hz]"); ax[2].set_ylim(0, 1)
ax[0].legend(fontsize=8); ax[2].legend(fontsize=8)
for a in ax: a.grid(alpha=.3)
ax[0].set_title("kishi 12/30 COP FRF(5試行平均波形を出力, 20 s窓, 0.05 Hz刻み)")
plt.tight_layout(); plt.savefig(HERE / "kishi_46freq_cop_frf_20s.png", dpi=140)
print(pd.DataFrame(dict(f=f[m], gain=abs(H[m]), phase=np.degrees(np.angle(H[m])), coh=coh[m])).round(2).to_string(index=False))
