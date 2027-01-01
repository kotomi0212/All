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
plt.rcParams["font.family"]="Times New Roman"; plt.rcParams["font.size"]=10
SAVED = ALL / "research_sync/recordings/saved"
rows = []
for d in sorted(SAVED.glob("20261230_kishi_100s_bandlimited_005_05hz_equal_velocity_30cm_*")):
    meta = json.loads(next(d.glob("*metadata.json")).read_text(encoding="utf-8-sig"))
    if meta["termination"] != "complete": continue
    ct, _, el, vel, *_ = read_signals(d, meta)
    b = pd.read_csv(source_file(d, "combalance.csv"))
    cop = (b.sensor_Mx_Nm / b.sensor_Fz_N).to_numpy() * 1000            # mm
    rows.append((d.name[-3:], el, vel, ct, cop - cop[(ct >= 0) & (ct <= 100)].mean()))
# ---- 5試行平均(共通時間軸 100 Hz に補間して加算平均, フィルタなし)
t = np.arange(0, 100, .01)
C = np.array([np.interp(t, ct, cop) for _, _, _, ct, cop in rows]); C -= C.mean(1, keepdims=True)
u = np.interp(t, rows[0][1], rows[0][2]); cm = C.mean(0)
fig, ax = plt.subplots(2, 1, figsize=(7.2, 3.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.3]))
ax[0].plot(t, u, "k", lw=1); ax[0].set_ylabel("Stimulus velocity [m/s]"); ax[0].grid(alpha=.3)
for c in C: ax[1].plot(t, c, color="tab:red", lw=.5, alpha=.25)
ax[1].plot(t, cm, color="tab:red", lw=1.4, label=f"Mean of {len(rows)} trials"); ax[1].set_ylabel("AP COP [mm]"); ax[1].grid(alpha=.3)
ax[1].legend(loc="upper right"); ax[1].set_xlabel("Time [s]")
plt.tight_layout(); plt.savefig(HERE / "fig2_waveform_en.png", dpi=220)
