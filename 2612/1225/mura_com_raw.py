"""mura COM(AP)(園部・井上2019)の生波形(フィルタ・補間なし。100 Hzのサンプルそのまま)。刺激開始前(-3〜-1 s)の平均を引くのみ(自然動揺は0〜2 s)。"""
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


def sig(name):
    f = SAVED / name
    meta = json.loads((f / f"{name}_metadata.json").read_text(encoding="utf-8-sig"))
    q = pd.read_csv(f / f"{name}_quest.csv")
    b = pd.read_csv(f / f"{name}_combalance.csv")
    qt, el = q.pc_mapped_time_s.to_numpy(), q.stimulus_elapsed_s.to_numpy()
    sl, off = np.polyfit(qt - qt[0], el, 1)
    t = (b.pc_estimated_sample_time_s.to_numpy() - qt[0]) * sl + off
    ob = -float(meta["device_parameters"]["FpAz0"])
    h = meta["participant"]["height_cm"] / 100
    m = meta["weight_estimate"]["body_mass_kg"]
    mb, lb, jb = 0.978 * m, 0.513 * h, 0.0473 * m * h**2
    lever = ob + jb / (mb * lb) + 0.039 * h + lb  # 園部・井上2019、台車固定なので加速度項なし
    x = 1000 * (b.sensor_Mx_Nm - lever * b.sensor_Fy_N).to_numpy() / (mb * 9.80665)
    return t, x, meta["stimulus"].get("duration_s")


fig, axes = plt.subplots(3, 1, figsize=(13, 9), layout="constrained")
for ax, (title, name, (a, z)) in zip(axes, CASES):
    t, x, dur = sig(name)
    x = x - x[(t >= a) & (t < z)].mean()
    end = dur if dur else 100
    k = (t >= (-3 if a < 0 else 0)) & (t <= end)
    ax.plot(t[k], x[k], lw=.6, color="#123c6d")
    ax.axhline(0, color="#637280", lw=.6)
    ax.set(title=title, ylabel="COM変位(AP) [mm]", xlim=(t[k][0], end))
    ax.grid(alpha=.3)
axes[-1].set_xlabel("刺激開始からの時間 [s]")
fig.suptitle("mura COM(AP) 生波形(フィルタなし・刺激開始前の平均を引くのみ)", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"mura_com_raw.{ext}", dpi=160)



