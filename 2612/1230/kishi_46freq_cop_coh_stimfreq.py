"""kishi 12/30 46周波数刺激: 刺激周波数(0.05-0.50 Hz, 0.01刻み46点)だけのコヒーレンス。入力=VR速度, 出力=前後COP。区間 5-95 s。
各刺激周波数で単一周波数DFT(矩形窓)→ 5試行のアンサンブル(試行を平均単位とする)でコヒーレンス
  γ² = |Σ Y U*|² / (Σ|U|² Σ|Y|²)。013(途中終了)は除外。ノイズのみの期待値 ≈ 1/K、95%信頼限界 = 1-0.05^(1/(K-1)) (Halliday 1995)。
注意: 0.01 Hz刻みの刺激は90 s窓の周波数分解能(0.0111 Hz)では完全には分離できず、隣接成分の漏れを含む。"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ALL = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ALL / "2611/261130")); sys.path.insert(0, str(ALL / "2611/1211_seguchi_repeats"))
from plot_grid_ap_com import read_signals, source_file
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
T = np.arange(5, 95, .01); rows = []; FR = None
for d in sorted((ALL / "research_sync/recordings/saved").glob("20261230_kishi_100s_bandlimited_005_05hz_equal_velocity_30cm_*")):
    meta = json.loads(next(d.glob("*metadata.json")).read_text(encoding="utf-8-sig"))
    if meta["termination"] != "complete": continue
    FR = np.array(meta["stimulus"]["frequencies_hz"]) if isinstance(meta["stimulus"], dict) else FR
    ct, _, el, vel, *_ = read_signals(d, meta); b = pd.read_csv(source_file(d, "combalance.csv"))
    cop = np.interp(T, ct, (b.sensor_Mx_Nm / b.sensor_Fz_N).to_numpy() * 1000)
    rows.append((d.name[-3:], np.interp(T, el, vel), cop))
if FR is None: FR = np.round(np.arange(.05, .505, .01), 2)
E = np.exp(-2j * np.pi * np.outer(FR, T))
dft = lambda x: E @ (x - x.mean())
U = np.array([dft(u) for _, u, _ in rows]); Y = np.array([dft(y) for *_, y in rows]); K = len(rows)
coh = abs((Y * U.conj()).sum(0)) ** 2 / ((abs(U) ** 2).sum(0) * (abs(Y) ** 2).sum(0))
H = (Y * U.conj()).sum(0) / (abs(U) ** 2).sum(0); CL = 1 - .05 ** (1 / (K - 1))
pd.DataFrame(dict(freq_hz=FR, coherence=coh, gain_mm_per_mps=abs(H), phase_deg=np.degrees(np.angle(H)))).to_csv(HERE / "kishi_46freq_cop_coh_stimfreq.csv", index=False)
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(FR, coh, "k-o", ms=4); ax.axhline(1 / K, c="gray", ls="--", lw=.8, label=f"ノイズ期待値≈1/{K}")
ax.axhline(CL, c="tab:red", ls=":", lw=.9, label=f"95%信頼限界 {CL:.2f} (K={K})")
ax.set_ylim(0, 1); ax.set_xlabel("刺激周波数 [Hz]"); ax.set_ylabel("コヒーレンス"); ax.grid(alpha=.3); ax.legend(fontsize=8)
ax.set_title("kishi 12/30 COP×VR速度のコヒーレンス(刺激46周波数のみ, 5試行アンサンブル, 5–95 s)")
plt.tight_layout(); plt.savefig(HERE / "kishi_46freq_cop_coh_stimfreq.png", dpi=140)
print("K=", K, "CL=%.3f" % CL, "有意(>CL)の周波数数", int((coh > CL).sum()), "/", len(FR))
for lo, hi in [(.05, .1), (.11, .2), (.21, .3), (.31, .4), (.41, .5)]:
    s = (FR >= lo - 1e-9) & (FR <= hi + 1e-9); print(f"{lo}-{hi}Hz 平均 {coh[s].mean():.2f}")
