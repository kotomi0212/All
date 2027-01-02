"""kishi 12/30 46周波数刺激: 刺激周波数(0.05-0.50 Hz, 0.01刻み46点)のみのコヒーレンス。入力=VR速度, 出力=前後COP速度・COP変位・頭部加速度。区間 5-95 s。
各刺激周波数で単一周波数DFT → 5試行アンサンブルで γ² = |ΣYU*|²/(Σ|U|²Σ|Y|²)。013(途中終了)は除外。ノイズ期待値 1/K, 95%信頼限界 1-0.05^(1/(K-1))。
COP速度は変位の差分(np.gradient)。"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ALL = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ALL / "2611/261130")); sys.path.insert(0, str(ALL / "2611/1211_seguchi_repeats"))
from plot_grid_ap_com import read_signals, source_file
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
T = np.arange(5, 95, .01); rows = []; FR = np.round(np.arange(.05, .505, .01), 2)
for d in sorted((ALL / "research_sync/recordings/saved").glob("20261230_kishi_100s_bandlimited_005_05hz_equal_velocity_30cm_*")):
    meta = json.loads(next(d.glob("*metadata.json")).read_text(encoding="utf-8-sig"))
    if meta["termination"] != "complete": continue
    ct, _, el, vel, *_ = read_signals(d, meta); b = pd.read_csv(source_file(d, "combalance.csv"))
    p = meta["device_parameters"]; ar = ["G2", "G4", "G8", "G16"].index(p["AccelRange"])
    scale = np.array(p["AccelPrf"]["values"]).reshape(2, 3, 4)[1, 2, ar]; zero = np.array(p["AccelZero"]["values"]).reshape(2, 3, 4)[1, 2, ar]
    tt = np.arange(4, 96, .01); c = np.interp(tt, ct, (b.sensor_Mx_Nm / b.sensor_Fz_N).to_numpy() * 1000)
    cv = np.gradient(c, .01)[(tt >= 5 - 1e-9) & (tt < 95 - 1e-9)][:len(T)]; cd = c[(tt >= 5 - 1e-9) & (tt < 95 - 1e-9)][:len(T)]
    rows.append((np.interp(T, el, vel), {"COP速度": cv, "COP変位": cd, "頭部加速度": np.interp(T, ct, (b.external_imu_count_2.to_numpy() - zero) * scale * 9.80665 * 1000)}))
E = np.exp(-2j * np.pi * np.outer(FR, T)); dft = lambda x: E @ (x - x.mean()); K = len(rows); CL = 1 - .05 ** (1 / (K - 1))
U = np.array([dft(r[0]) for r in rows]); res = {}
for k in rows[0][1]:
    Y = np.array([dft(r[1][k]) for r in rows]); res[k] = abs((Y * U.conj()).sum(0)) ** 2 / ((abs(U) ** 2).sum(0) * (abs(Y) ** 2).sum(0))
pd.DataFrame(dict(freq_hz=FR, **{f"coh_{k}": v for k, v in res.items()})).to_csv(HERE / "kishi_46freq_stimfreq_coh_3out.csv", index=False)
fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
for a, (k, v), c in zip(ax, res.items(), ["tab:green", "tab:red", "tab:blue"]):
    a.plot(FR, v, "-o", c=c, ms=4); a.axhline(1 / K, c="gray", ls="--", lw=.8, label=f"ノイズ期待値≈1/{K}"); a.axhline(CL, c="k", ls=":", lw=.9, label=f"95%信頼限界 {CL:.2f}")
    a.set_ylim(0, 1); a.set_ylabel(f"コヒーレンス\n({k})"); a.grid(alpha=.3); a.legend(fontsize=7, loc="upper right")
ax[-1].set_xlabel("刺激周波数 [Hz]"); ax[0].set_title("kishi 12/30 刺激46周波数のみのコヒーレンス(入力=VR速度, 5試行アンサンブル, 5–95 s)")
plt.tight_layout(); plt.savefig(HERE / "kishi_46freq_stimfreq_coh_3out.png", dpi=140)
print("K=", K, "CL=%.3f" % CL)
for k, v in res.items(): print(k, "限界超え", int((v > CL).sum()), "/46", [f"{x:.2f}" for x in FR[v > CL]], "平均 %.2f" % v.mean())
