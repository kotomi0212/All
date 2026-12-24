"""等速(12/7・12/8 の94 s 前進→後退, 5/10/50/100/500 cm/s)のCOP(AP)波形。
COP(AP) = (Mx - origin_below*Fy)/Fz, origin_below=-FpAz0（cop_movie.py と同じ）。基準区間(0〜5 s)の平均を0、5 Hzゼロ位相LPF。前が正。
seguchi(実験者本人)は解析対象外のため除く。"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "261130"))
from plot_grid_ap_com import SOURCE, source_file

HERE = Path(__file__).resolve().parent
RATE = 100
SPEEDS = (5, 10, 50, 100, 500)
EXCLUDE = {"seguchi"}
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
sos = butter(4, 5, fs=RATE, output="sos")
rows, data = [], {}
for f in sorted(p for p in SOURCE.iterdir() if p.name[:9] in ("20261207_", "20261208_") and "_94s_ap_constant_" in p.name):
    meta = json.loads(source_file(f, "metadata.json").read_text(encoding="utf-8-sig"))
    s = meta["participant"]["subject"]
    if s in EXCLUDE or meta["termination"] != "complete": continue
    v = round(100 * meta["stimulus"]["velocity_m_s"])
    q = pd.read_csv(source_file(f, "quest.csv")); b = pd.read_csv(source_file(f, "combalance.csv"))
    qt, el = q.pc_mapped_time_s.to_numpy(), q.stimulus_elapsed_s.to_numpy()
    sl, off = np.polyfit(qt - qt[0], el, 1); t = (b.pc_estimated_sample_time_s.to_numpy() - qt[0]) * sl + off
    ob = -float(meta["device_parameters"]["FpAz0"])
    ap = (b.sensor_Mx_Nm - ob * b.sensor_Fy_N).to_numpy() / b.sensor_Fz_N.to_numpy()
    tt = np.arange(t[0], t[-1], 1 / RATE); x = sosfiltfilt(sos, np.interp(tt, t, ap))
    st = meta["stimulus"]; b0, b1 = st["baseline_interval_s"]
    x = 1000 * (x - x[(tt >= b0) & (tt < b1)].mean())
    m = (tt >= 0) & (tt <= st["duration_s"])
    data[s, v] = (tt[m], x[m], st)
    rows.append(pd.DataFrame(dict(subject=s, speed_cm_s=v, t_s=tt[m], cop_ap_mm=x[m])))
pd.concat(rows).to_csv(HERE / "cop_constant_velocity.csv", index=False, encoding="utf-8-sig", float_format="%.6g")
subs = sorted({s for s, _ in data}); cols = plt.cm.tab10(np.arange(len(subs)))
fig, axes = plt.subplots(len(SPEEDS), 1, figsize=(13, 13), sharex=True, layout="constrained")
for ax, v in zip(axes, SPEEDS):
    st = None
    for c, s in zip(cols, subs):
        if (s, v) not in data: continue
        t, x, st = data[s, v]; ax.plot(t, x, color=c, lw=.9, label=s)
    for blk, col in zip(st["motion_blocks"], ("#dcebf5", "#f8e6dc")):
        ax.axvspan(*blk["motion_interval_s"], color=col, zorder=0)
    ax.axhline(0, color="#aab", lw=.6); ax.set_ylabel(f"{v} cm/s\nCOP(AP) [mm]")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(ncol=len(subs), fontsize=8, loc="upper right")
axes[-1].set_xlabel("時間 [s]（青帯=前進, 橙帯=後退。基準0〜5 sの平均を0、前が正）"); axes[-1].set_xlim(0, 94)
fig.suptitle("等速刺激時のCOP(AP)波形（5 Hz LPF、seguchi除く）", fontsize=14)
fig.savefig(HERE / "cop_constant_velocity.png", dpi=110)
print(len(data), "trials", subs)
