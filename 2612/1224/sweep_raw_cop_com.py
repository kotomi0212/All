"""視覚刺激(スイープ)代表1試行の、フィルタなしの生波形: COP(AP)とCOM(AP)。サンプル(100 Hz)そのまま、平均除去も補間もなし。
COM推定は静止立位(quiet_stance_lowpass2.py)と同じ式(園部・井上2019, 台車固定として加速度項なし)。"""
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sweep_cop_raw import REP, COND, SOURCE, HERE, source_file  # noqa: E402

plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})


def raw_signals(folder):
    meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))
    q = pd.read_csv(source_file(folder, "quest.csv"))
    b = pd.read_csv(source_file(folder, "combalance.csv"))
    qt, el = q.pc_mapped_time_s.to_numpy(), q.stimulus_elapsed_s.to_numpy()
    sl, off = np.polyfit(qt - qt[0], el, 1)
    t = (b.pc_estimated_sample_time_s.to_numpy() - qt[0]) * sl + off
    ob = -float(meta["device_parameters"]["FpAz0"])
    cop = 1000 * ((b.sensor_Mx_Nm - ob * b.sensor_Fy_N) / b.sensor_Fz_N).to_numpy()
    h = meta["participant"]["height_cm"] / 100
    m = meta["weight_estimate"]["body_mass_kg"]
    mb, lb, jb = 0.978 * m, 0.513 * h, 0.0473 * m * h**2
    lever = ob + jb / (mb * lb) + 0.039 * h + lb
    com = 1000 * (b.sensor_Mx_Nm - lever * b.sensor_Fy_N).to_numpy() / (mb * 9.80665)
    return t, cop, com, meta["stimulus"]


fig, axes = plt.subplots(4, 1, figsize=(13, 11), layout="constrained")
i = 0
for s, (date, n, col) in REP.items():
    t, cop, com, stim = raw_signals(SOURCE / f"{date}_{s}_{COND}_{n:03}")
    k = (t >= -3) & (t <= stim["duration_s"])
    for name, y in (("COP", cop), ("COM", com)):
        ax = axes[i]; i += 1
        ax.plot(t[k], y[k], lw=.7, color=col)
        ax.set(title=f"{s}(試行{n}, {date[4:6]}/{date[6:]}) {name}(AP) 生波形", xlabel="刺激開始からの時間 [s]",
               ylabel=f"{name}変位(AP) [mm]", xlim=(-3, stim["duration_s"]))
        ax.grid(alpha=.3)
fig.suptitle("視覚刺激(スイープ)代表1試行 フィルタなしの生波形(平均除去なし)", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"sweep_raw_cop_com.{ext}", dpi=160)
