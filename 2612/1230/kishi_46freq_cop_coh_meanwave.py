"""kishi 12/30 46周波数刺激: 5試行のCOP波形を時間軸で平均した1本に対するコヒーレンス。入力=VR速度(全試行共通), 出力=平均COP。
区間 5-95 s, 20 s窓(ハン窓, 50%重なり)のWelch法 → 8セグメント, 0.05 Hz刻み。013(途中終了)は除外。
比較として、各試行単独(同条件)のコヒーレンスの平均も重ねる。ノイズのみの期待値 ≈ 1/8, 95%信頼限界 = 1-0.05^(1/7)。"""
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
    rows.append((d.name[-3:], np.interp(T, el, vel), np.interp(T, ct, (b.sensor_Mx_Nm / b.sensor_Fz_N).to_numpy() * 1000)))
kw = dict(fs=FS, window="hann", nperseg=NP, noverlap=NO, detrend="constant")
def coh(u, y):
    f, Pu = signal.welch(u, **kw); _, Py = signal.welch(y, **kw); _, Puy = signal.csd(u, y, **kw); return f, abs(Puy) ** 2 / (Pu * Py), Puy / Pu
u = rows[0][1]; ym = np.mean([r[2] for r in rows], axis=0)
f, cm, H = coh(u, ym); ct_ = np.mean([coh(r[1], r[2])[1] for r in rows], axis=0)
K = (len(T) - NP) // (NP - NO) + 1; CL = 1 - .05 ** (1 / (K - 1)); m = (f > 0) & (f <= 1.0)
pd.DataFrame(dict(freq_hz=f, coh_meanwave=cm, coh_single_trial_avg=ct_, gain_mm_per_mps=abs(H), phase_deg=np.degrees(np.angle(H)))).to_csv(HERE / "kishi_46freq_cop_coh_meanwave.csv", index=False)
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(f[m], cm[m], "k-o", ms=4, label=f"5試行の波形平均COP")
ax.plot(f[m], ct_[m], "-s", c="tab:blue", ms=3, alpha=.7, label="各試行単独(5試行の平均)")
ax.axhline(1 / K, c="gray", ls="--", lw=.8, label=f"ノイズ期待値≈1/{K}"); ax.axhline(CL, c="tab:red", ls=":", lw=.9, label=f"95%信頼限界 {CL:.2f} (K={K})")
ax.axvspan(.05, .5, color="orange", alpha=.08); ax.set_ylim(0, 1); ax.grid(alpha=.3); ax.legend(fontsize=8)
ax.set_xlabel("周波数 [Hz]"); ax.set_ylabel("コヒーレンス"); ax.set_title("kishi 12/30 COP波形平均×VR速度のコヒーレンス(20 s窓, 5–95 s, 0.05 Hz刻み)")
plt.tight_layout(); plt.savefig(HERE / "kishi_46freq_cop_coh_meanwave.png", dpi=140)
print("K=", K, "CL=%.3f" % CL)
for lo, hi in [(.05, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .5), (.6, 1.0)]:
    s = (f >= lo - 1e-9) & (f <= hi + 1e-9); print(f"{lo}-{hi}Hz 波形平均 {cm[s].mean():.2f}  単独試行平均 {ct_[s].mean():.2f}")
