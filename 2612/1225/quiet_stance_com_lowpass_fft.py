"""静止立位(100 s)のAP方向COM: 生波形+2 Hzローパス重ね合わせ、および0〜1 HzのFFTゲイン.
mura=被験者1。seguchi(実験者)は除外。"""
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
SUBJECTS = [("mura", "被験者1")]


def load_raw_com(folder):
    """COM推定は園部・井上2019。ハイパスなしの生波形[mm]。"""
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


sos = butter(4, 2, btype="low", fs=RATE, output="sos")
data = []
for name, label in SUBJECTS:
    folder, = SAVED.glob(f"*_{name}_100s_rest_*")
    t, x = load_raw_com(folder)
    data.append((label, t, x - x.mean()))

fig, ax = plt.subplots(figsize=(13, 4), layout="constrained")
for label, t, x in data:
    ax.plot(t, x, lw=.7, color="#8ba2b1", label="生波形")
    ax.plot(t, sosfiltfilt(sos, x), lw=1.1, color="#bc641c", label="2 Hzローパス")
    ax.set(title=label, xlabel="時間 [s]", ylabel="COM変位(AP) [mm]", xlim=(0, 100))
    ax.grid(alpha=.3)
ax.legend(loc="upper right", ncols=2)
fig.suptitle("被験者1 静止立位(100 s) COM変位の生波形と2 Hzローパス(4次・ゼロ位相、平均除去のみ)", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"quiet_stance_com_lowpass2.{ext}", dpi=160)

fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
for i, (label, t, x) in enumerate(data):
    w = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * w)) * 2 / w.sum()   # 振幅ゲイン[mm]
    f = np.fft.rfftfreq(len(x), DT)
    ax.plot(f, spec, lw=1.2, color=plt.cm.tab10(i), label=label)
ax.set(xlabel="周波数 [Hz]", ylabel="振幅ゲイン [mm]", xlim=(0, 1))
ax.grid(alpha=.3)
ax.set_title("被験者1 静止立位(100 s) COM変位のFFT振幅(ハン窓・平均除去・ハイパスなし)")
for ext in ("png", "svg"):
    fig.savefig(HERE / f"quiet_stance_com_fft_0to1Hz.{ext}", dpi=160)
