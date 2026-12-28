"""mura COP(AP)の生波形(フィルタ・補間なし。100 Hzのサンプルそのまま)。刺激開始前(-3〜-1 s)の平均を引くのみ(自然動揺は0〜2 s)。"""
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
for ax, (title, name, (a, z)) in zip(axes, CASES):
    t, x, dur = cop(name)
    x = x - x[(t >= a) & (t < z)].mean()
    end = dur if dur else 100
    k = (t >= (-3 if a < 0 else 0)) & (t <= end)
    ax.plot(t[k], x[k], lw=.6, color="#123c6d")
    ax.axhline(0, color="#637280", lw=.6)
    ax.set(title=title, ylabel="COP変位(AP) [mm]", xlim=(t[k][0], end))
    ax.grid(alpha=.3)
axes[-1].set_xlabel("刺激開始からの時間 [s]")
fig.suptitle("mura COP(AP) 生波形(フィルタなし・刺激開始前の平均を引くのみ)", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"mura_cop_raw.{ext}", dpi=160)

