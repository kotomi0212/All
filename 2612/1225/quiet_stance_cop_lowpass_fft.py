"""静止立位(100 s)のAP方向COP: 生波形+2 Hzローパス重ね合わせ、および0〜1 HzのFFTゲイン.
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


def load_raw_cop(folder):
    """COP=(Mx-原点高さ*Fy)/Fz。ハイパスなしの生波形[mm]。"""
    n = folder.name
    meta = json.loads((folder / f"{n}_metadata.json").read_text(encoding="utf-8-sig"))
    quest = pd.read_csv(folder / f"{n}_quest.csv")
    bal = pd.read_csv(folder / f"{n}_combalance.csv")
    qpc, fpc = quest.pc_mapped_time_s.to_numpy(), bal.pc_estimated_sample_time_s.to_numpy()
    slope, icpt = np.polyfit(qpc - qpc[0], quest.stimulus_elapsed_s.to_numpy(), 1)
    el = (fpc - qpc[0]) * slope + icpt
    ob = -float(meta["device_parameters"]["FpAz0"])
    com = 1000 * ((bal.sensor_Mx_Nm - ob * bal.sensor_Fy_N) / bal.sensor_Fz_N).to_numpy()
    t = np.arange(0, 100, DT)
    t = t[(t >= el[0]) & (t <= el[-1])]
    return t, np.interp(t, el, com)


sos = butter(4, 2, btype="low", fs=RATE, output="sos")
data = []
for name, label in SUBJECTS:
    folder, = SAVED.glob(f"*_{name}_100s_rest_*")
    t, x = load_raw_cop(folder)
    data.append((label, t, x))

fig, ax = plt.subplots(figsize=(13, 4), layout="constrained")
for label, t, x in data:
    x = x - x[t < 2].mean()   # ゼロ点補正: 開始直後0〜2 sの平均を引く
    ax.plot(t, x, lw=.7, color="#bc641c")
    ax.set(xlabel="時間 [s]", ylabel="COP変位(AP) [mm]", xlim=(0, 100))
    ax.grid(alpha=.3)
fig.suptitle("被験者1 静止立位(100 s) COP変位の生波形(開始0〜2 sの平均でゼロ点補正)", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"quiet_stance_cop_raw.{ext}", dpi=160)

fig, ax = plt.subplots(figsize=(6.5, 6.5), layout="constrained")
for i, (label, t, x) in enumerate(data):
    x = x - x.mean()
    w = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * w)) * 2 / w.sum()   # 振幅ゲイン[mm]
    f = np.fft.rfftfreq(len(x), DT)
    ax.plot(f, spec, lw=1.2, color="#bc641c", label=label)
ax.set(xlabel="周波数 [Hz]", ylabel="振幅ゲイン [mm]", xlim=(0, 1))
ax.grid(alpha=.3)
ax.set_title("被験者1 静止立位(100 s) COP変位のFFT振幅(ハン窓・平均除去・ハイパスなし)")
for ext in ("png", "svg"):
    fig.savefig(HERE / f"quiet_stance_cop_fft_0to1Hz.{ext}", dpi=160)
