"""2 Hzローパス波形から0.05 Hzトレンドを除去した波形(12/10静止立位, kamiya・otsubo・takato)."""
from pathlib import Path

import matplotlib
import numpy as np
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quiet_stance_lowpass2 import load_raw_com, SAVED, RATE  # noqa: E402  (図も再生成される)

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
lp = butter(4, 2, btype="low", fs=RATE, output="sos")
tr = butter(4, 0.05, btype="low", fs=RATE, output="sos")
fig, axes = plt.subplots(3, 1, figsize=(13, 9), layout="constrained")
for ax, name in zip(axes, ["kamiya", "otsubo", "takato"]):
    folder, = SAVED.glob(f"20261210_{name}_100s_rest_*")
    t, x = load_raw_com(folder)
    x = x - x.mean()
    y = sosfiltfilt(lp, x)
    y = y - sosfiltfilt(tr, x, padlen=len(x) - 1)
    ax.plot(t, y, lw=1, color="#bc641c")
    ax.axhline(0, color="#637280", lw=.7)
    ax.set(title=name, xlabel="時間 [s]", ylabel="COM変位(AP) [mm]", xlim=(0, 100))
    ax.grid(alpha=.3)
fig.suptitle("静止立位(12/10, 100 s) 2 Hzローパス波形から0.05 Hzトレンドを除去", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"quiet_stance_detrended.{ext}", dpi=160)
