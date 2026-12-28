"""12/10の静止立位COM変位(AP)の生波形に2 Hzローパス波形を重ねる(kamiya・otsubo・takato)."""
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
RATE, DT = 90, 1 / 90
plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})


def load_raw_com(folder):
    """既存の静止立位解析と同じCOM推定(園部・井上2019)。ハイパスは掛けない生波形[mm]。"""
    n = folder.name
    meta = json.loads((folder / f"{n}_metadata.json").read_text(encoding="utf-8-sig"))
    quest = pd.read_csv(folder / f"{n}_quest.csv")
    bal = pd.read_csv(folder / f"{n}_combalance.csv")
    qpc, fpc = quest.pc_mapped_time_s.to_numpy(), bal.pc_estimated_sample_time_s.to_numpy()
    slope, icpt = np.polyfit(qpc - qpc[0], quest.stimulus_elapsed_s.to_numpy(), 1)
    el = (fpc - qpc[0]) * slope + icpt
    h = meta["participant"]["height_cm"] / 100
    m = meta["weight_estimate"]["body_mass_kg"]
    mb, lb, jb = 0.978 * m, 0.513 * h, 0.0473 * m * h**2
    lever = -float(meta["device_parameters"]["FpAz0"]) + jb / (mb * lb) + 0.039 * h + lb
    com = 1000 * (bal.sensor_Mx_Nm - lever * bal.sensor_Fy_N) / (mb * 9.80665)
    t = np.arange(0, 100, DT)
    t = t[(t >= el[0]) & (t <= el[-1])]
    return t, np.interp(t, el, com)


fig, axes = plt.subplots(3, 1, figsize=(13, 9), layout="constrained")
sos = butter(4, 2, btype="low", fs=RATE, output="sos")
sos_trend = butter(4, 0.05, btype="low", fs=RATE, output="sos")
for ax, name in zip(axes, ["kamiya", "otsubo", "takato"]):
    folder, = SAVED.glob(f"20261210_{name}_100s_rest_*")
    t, x = load_raw_com(folder)
    x = x - x.mean()
    ax.plot(t, x, lw=.7, color="#8ba2b1", label="生波形")
    ax.plot(t, sosfiltfilt(sos, x), lw=1.1, color="#bc641c", label="2 Hzローパス(4次・ゼロ位相)")
    ax.plot(t, sosfiltfilt(sos_trend, x, padlen=len(x) - 1), lw=1.8, color="#123c6d", label="0.05 Hzトレンド")
    ax.set(title=name, xlabel="時間 [s]", ylabel="COM変位(AP) [mm]", xlim=(0, 100))
    ax.grid(alpha=.3)
    ax.legend(loc="upper right", ncols=3)
fig.suptitle("静止立位(12/10, 100 s) COM変位の生波形と2 Hzローパス・0.05 Hzトレンド(平均除去のみ)", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"quiet_stance_lowpass2.{ext}", dpi=160)
