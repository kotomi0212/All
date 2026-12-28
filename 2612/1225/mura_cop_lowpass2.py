"""mura(被験者1)の自然動揺(12/10... 11/29 100 s静止)・0.2 Hz単独・0.4 Hz単独(各・代表1試行)のCOP(AP)生波形に2 Hzローパス(4次・ゼロ位相)を重ねる。
刺激開始前(-3〜-1 s)の平均を引いて補正。自然動揺は記録が0 sから始まるため、開始直後0〜2 sの平均で代用。"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SAVED = HERE.parents[1] / "research_sync" / "recordings" / "saved"
RATE = 100
plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
CASES = [("自然動揺(100 s静止, 11/29)", "20261129_mura_100s_rest_001", (0, 2)),
         ("0.2 Hz単独(試行1, 12/20)", "20261220_mura_pilot_ap_single_sine_20cm_s_0.2hz_15cycles_001", (-3, -1)),
         ("0.4 Hz単独(試行6, 12/20)", "20261220_mura_pilot_ap_single_sine_20cm_s_0.4hz_15cycles_006", (-3, -1))]


def cop(name):
    f = SAVED / name
    meta = json.loads((f / f"{name}_metadata.json").read_text(encoding="utf-8-sig"))
    q = pd.read_csv(f / f"{name}_quest.csv")
    b = pd.read_csv(f / f"{name}_combalance.csv")
    qt, el = q.pc_mapped_time_s.to_numpy(), q.stimulus_elapsed_s.to_numpy()
    sl, off = np.polyfit(qt - qt[0], el, 1)
    t = (b.pc_estimated_sample_time_s.to_numpy() - qt[0]) * sl + off
    ob = -float(meta["device_parameters"]["FpAz0"])
    x = 1000 * ((b.sensor_Mx_Nm - ob * b.sensor_Fy_N) / b.sensor_Fz_N).to_numpy()
    return t, x, meta["stimulus"].get("duration_s")


fig, axes = plt.subplots(3, 1, figsize=(13, 9), layout="constrained")
sos = butter(4, 2, fs=RATE, output="sos")
for ax, (title, name, (a, z)) in zip(axes, CASES):
    t, x, dur = cop(name)
    g = np.arange(np.ceil(t[0] * RATE), np.floor(t[-1] * RATE) + 1) / RATE
    y = np.interp(g, t, x)
    y -= y[(g >= a) & (g < z)].mean()
    end = dur if dur else 100
    k = (g >= (-3 if a < 0 else 0)) & (g <= end)
    low = sosfiltfilt(sos, y)
    ins = ax.inset_axes([.62, .08, .36, .5])
    for a_, w_, lw_ in ((ax, g[k], 1), (ins, None, 1)):
        a_.plot(g[k], low[k], lw=2.6, color="#f0a868", label="2 Hzローパス(4次・ゼロ位相)", zorder=2)
        a_.plot(g[k], y[k], lw=.6, color="#123c6d", label="生波形(100 Hz)", zorder=3)
    c = 40 if a >= 0 else 10
    ins.set(xlim=(c, c + 5), ylim=(y[(g >= c) & (g <= c + 5)].min() - 1, y[(g >= c) & (g <= c + 5)].max() + 1))
    ins.set_title("拡大(5 s)", fontsize=8); ins.tick_params(labelsize=7); ins.grid(alpha=.3)
    ax.indicate_inset_zoom(ins, edgecolor="#637280")
    ax.axhline(0, color="#637280", lw=.6)
    ax.set(title=title, ylabel="COP変位(AP) [mm]", xlim=(g[k][0], end))
    ax.grid(alpha=.3)
    ax.legend(loc="upper left", ncols=2, fontsize=8)
axes[-1].set_xlabel("刺激開始からの時間 [s]")
fig.suptitle("mura COP(AP): 生波形と2 Hzローパス(刺激開始前の平均で補正)", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"mura_cop_lowpass2.{ext}", dpi=160)


