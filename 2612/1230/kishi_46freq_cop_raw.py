"""kishi 12/30 46周波数刺激: 刺激(VR速度)と前後COP(生波形)の重ね描き。フィルタなし, 平均のみ除去。
COP_AP = +sensor_Mx_Nm / sensor_Fz_N (research_sync/analysis_tools/README の前後COP符号規約)。"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ALL = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ALL / "2611/261130")); sys.path.insert(0, str(ALL / "2611/1211_seguchi_repeats"))
from plot_grid_ap_com import read_signals, source_file
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
SAVED = ALL / "research_sync/recordings/saved"
rows = []
for d in sorted(SAVED.glob("20261230_kishi_100s_bandlimited_005_05hz_equal_velocity_30cm_*")):
    meta = json.loads(next(d.glob("*metadata.json")).read_text(encoding="utf-8-sig"))
    if meta["termination"] != "complete": continue
    ct, _, el, vel, *_ = read_signals(d, meta)
    b = pd.read_csv(source_file(d, "combalance.csv"))
    cop = (b.sensor_Mx_Nm / b.sensor_Fz_N).to_numpy() * 1000            # mm
    rows.append((d.name[-3:], el, vel, ct, cop - cop[(ct >= 0) & (ct <= 100)].mean()))
fig, ax = plt.subplots(len(rows), 1, figsize=(13, 2.4 * len(rows)), sharex=True)
for a, (n, el, vel, ct, cop) in zip(ax, rows):
    a.plot(el, vel, "k", lw=1); a.set_ylabel(f"試行{n}\n刺激速度 [m/s]"); a.grid(alpha=.3)
    b2 = a.twinx(); b2.plot(ct, cop, "tab:red", lw=.8); b2.set_ylabel("COP(前後) [mm]", color="tab:red"); a.set_xlim(-2, 102)
ax[0].set_title("刺激(VR速度, 黒・左軸)と前後COP(生波形・平均除去のみ, 赤・右軸)  kishi 12/30")
ax[-1].set_xlabel("時間 [s]"); plt.tight_layout(); plt.savefig(HERE / "kishi_46freq_cop_raw.png", dpi=130)
for n, el, vel, ct, cop in rows:
    m = (ct >= 0) & (ct <= 100); print(n, "COP p-p %.1f mm, SD %.1f mm" % (np.ptp(cop[m]), cop[m].std()))

# ---- 5試行平均(共通時間軸 100 Hz に補間して加算平均, フィルタなし)
t = np.arange(0, 100, .01)
C = np.array([np.interp(t, ct, cop) for _, _, _, ct, cop in rows]); C -= C.mean(1, keepdims=True)
u = np.interp(t, rows[0][1], rows[0][2]); cm = C.mean(0)
fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.3]))
ax[0].plot(t, u, "k", lw=1); ax[0].set_ylabel("刺激(VR速度) [m/s]"); ax[0].grid(alpha=.3)
for c in C: ax[1].plot(t, c, color="tab:red", lw=.5, alpha=.25)
ax[1].plot(t, cm, color="tab:red", lw=1.6, label=f"{len(rows)}試行平均"); ax[1].set_ylabel("COP(前後) [mm]"); ax[1].grid(alpha=.3)
ax[1].legend(loc="upper right"); ax[1].set_xlabel("時間 [s]")
ax[0].set_title(f"kishi 12/30 刺激(VR速度)と前後COP {len(rows)}試行平均(生波形・平均除去のみ。薄線=各試行)")
plt.tight_layout(); plt.savefig(HERE / "kishi_46freq_cop_raw_mean.png", dpi=130)
print("平均COP p-p %.1f mm, SD %.1f mm (各試行SD平均 %.1f mm)" % (np.ptp(cm), cm.std(), C.std(1).mean()))
