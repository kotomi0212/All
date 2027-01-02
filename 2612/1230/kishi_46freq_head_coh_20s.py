"""kishi 12/30 46周波数刺激: 20 s窓(ハン窓, 50%重なり)のWelch法でコヒーレンス。区間 5-100 s。入力=VR速度, 出力=前後頭部加速度(external_imu_count_2, mm/s², 他のhead_acc解析と同じ換算)。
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
    p = meta["device_parameters"]; ar = ["G2", "G4", "G8", "G16"].index(p["AccelRange"])
    scale = np.array(p["AccelPrf"]["values"]).reshape(2, 3, 4)[1, 2, ar]; zero = np.array(p["AccelZero"]["values"]).reshape(2, 3, 4)[1, 2, ar]
    cop = np.interp(T, ct, (b.external_imu_count_2.to_numpy() - zero) * scale * 9.80665 * 1000)
    rows.append((d.name[-3:], np.interp(T, el, vel), cop))
kw = dict(fs=FS, window="hann", nperseg=NP, noverlap=NO, detrend="constant")
S = {}
for n, u, y in rows:
    f, Puu = signal.welch(u, **kw); _, Pyy = signal.welch(y, **kw); _, Puy = signal.csd(u, y, **kw); S[n] = (Puu, Pyy, Puy)
coh = {n: abs(p[2]) ** 2 / (p[0] * p[1]) for n, p in S.items()}
Puu, Pyy, Puy = [np.mean([S[n][i] for n in S], axis=0) for i in range(3)]
cp = abs(Puy) ** 2 / (Puu * Pyy); H = Puy / Puu
um = np.mean([r[1] for r in rows], axis=0); ym = np.mean([r[2] for r in rows], axis=0)
_, Pmm = signal.welch(ym, **kw); _, Pmu = signal.welch(um, **kw); _, Pmx = signal.csd(um, ym, **kw); cm = abs(Pmx) ** 2 / (Pmu * Pmm)
K1 = (len(T) - NP) // (NP - NO) + 1
pd.DataFrame(dict(freq_hz=f, coh_pooled=cp, coh_mean_wave=cm, gain_mm_s2_per_mps=abs(H), phase_deg=np.degrees(np.angle(H)), **{f"coh_{n}": v for n, v in coh.items()})).to_csv(HERE / "kishi_46freq_head_coh_20s.csv", index=False)
m = (f > 0) & (f <= 1.0)
fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
for n, v in coh.items(): ax[0].plot(f[m], v[m], lw=.9, alpha=.7, label=f"試行{n}")
ax[0].axhline(1 / K1, c="gray", ls="--", lw=.8, label=f"ノイズ期待値≈1/{K1}"); ax[0].set_ylabel("コヒーレンス(試行ごと)"); ax[0].legend(fontsize=7, ncol=3); ax[0].set_ylim(0, 1)
ax[1].plot(f[m], cp[m], "k-o", ms=4, label="5試行プール"); ax[1].plot(f[m], cm[m], "b-s", ms=4, label="5試行平均波形を出力(8セグメント)"); ax[1].axhline(1 / (K1 * len(rows)), c="gray", ls="--", lw=.8, label=f"ノイズ期待値≈1/{K1 * len(rows)}"); ax[1].axhline(1 / K1, c="lightblue", ls=":", lw=.8); ax[1].legend(fontsize=8)
ax[1].set_ylabel("コヒーレンス(5試行)"); ax[1].set_xlabel("周波数 [Hz]"); ax[1].set_ylim(0, 1)
for a in ax: a.axvspan(.05, .5, color="orange", alpha=.08); a.grid(alpha=.3)
ax[0].set_title("kishi 12/30 頭部前後加速度×VR速度のコヒーレンス(20 s窓, 区間 5–100 s, 0.05 Hz刻み)")
plt.tight_layout(); plt.savefig(HERE / "kishi_46freq_head_coh_20s.png", dpi=140)
print("セグメント数/試行", K1, " 周波数刻み", f[1])
for lo, hi in [(.05, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .5), (.6, 1.0)]:
    s = (f >= lo) & (f <= hi); print(f"{lo}-{hi}Hz プール平均 {cp[s].mean():.2f}  試行平均 {np.mean([coh[n][s].mean() for n in coh]):.2f}")
i = np.argmax(np.where((f >= .05) & (f <= .5), cp, 0)); print("平均波形: "+" ".join(f"{lo}-{hi}Hz {cm[(f>=lo)&(f<=hi)].mean():.2f}" for lo,hi in [(.05,.1),(.1,.2),(.2,.3),(.3,.4),(.4,.5),(.6,1.0)]))
print("プール最大 %.2f @ %.2f Hz" % (cp[i], f[i]))
