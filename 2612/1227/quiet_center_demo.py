"""自然動揺(静止立位 12/10, otsubo)の振動中心: 移動平均の窓幅(3, 5, 10 s)と0.05 Hzトレンドを比較。
静止立位には刺激周期がないので、窓幅は自分で決める必要がある。"""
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
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]


def load_raw_com(folder):  # quiet_stance_lowpass2.py と同じCOM推定(園部・井上2019)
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


folder, = SAVED.glob("20261210_otsubo_100s_rest_*")
t, x = load_raw_com(folder)
x = x - x[t < 2].mean()
low = sosfiltfilt(butter(4, 2, fs=RATE, output="sos"), x)
trend = sosfiltfilt(butter(4, 0.05, fs=RATE, output="sos"), x, padlen=len(x) - 1)


def ma(sig, sec):
    w = int(round(sec * RATE))
    return np.convolve(sig, np.ones(w) / w, mode="same")


fig, ax = plt.subplots(figsize=(13, 5), layout="constrained")
ax.plot(t, low, lw=.9, color="#8ba2b1", label="COM(AP) 2 Hzローパス")
for sec, col in ((3, "#1a9641"), (5, "#d7191c"), (10, "#e08a00")):
    ax.plot(t, ma(low, sec), lw=1.8, color=col, label=f"{sec} s 移動平均")
ax.plot(t, trend, lw=2.2, color="#123c6d", ls="--", label="0.05 Hzトレンド")
ax.axhline(0, color="#637280", lw=.5); ax.grid(alpha=.3); ax.legend(loc="upper right", ncols=3, fontsize=8)
ax.set(xlabel="時間 [s]", ylabel="COM変位(AP) [mm]", xlim=(0, 100))
ax.set_title("自然動揺(静止立位 12/10, otsubo)の振動中心: 移動平均の窓幅の違いと0.05 Hzトレンド")
for e in ("png", "svg"):
    fig.savefig(HERE / f"quiet_center_demo.{e}", dpi=160)
for sec in (3, 5, 10):
    print(sec, "s MA - trend RMS %.2f mm" % (ma(low, sec) - trend)[int(10 * RATE):-int(10 * RATE)].std())
