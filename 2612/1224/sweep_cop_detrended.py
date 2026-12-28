"""代表1試行のCOP変位(AP): 2 Hzローパス波形から0.05 Hzトレンドを除去(suzuki_ta・otsubo)。"""
import matplotlib
import numpy as np
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sweep_cop_raw import REP, COND, SOURCE, HERE, cop_raw  # noqa: E402

RATE = 100
lp = butter(4, 2, fs=RATE, output="sos")
tr = butter(4, 0.05, fs=RATE, output="sos")
fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), layout="constrained")
for ax, (s, (date, n, c)) in zip(axes, REP.items()):
    t, x, stim = cop_raw(SOURCE / f"{date}_{s}_{COND}_{n:03}")
    end = stim["duration_s"]
    grid = np.arange(np.ceil(t[0] * RATE), np.floor(t[-1] * RATE) + 1) / RATE
    y = np.interp(grid, t, x)
    d = sosfiltfilt(lp, y) - sosfiltfilt(tr, y, padlen=len(y) - 1)
    k = (grid >= -3) & (grid <= end)
    ax.plot(grid[k], d[k], lw=1, color=c)
    for blk in stim["frequency_blocks"]:
        ax.axvline(blk["analysis_interval_s"][0], color="#dce3eb", lw=.7, zorder=0)
    ax.axhline(0, color="#637280", lw=.6)
    ax.set(title=f"{s}(試行{n}, {date[4:6]}/{date[6:]})", xlabel="刺激開始からの時間 [s]",
           ylabel="COP変位(AP) [mm]", xlim=(-3, end))
    ax.grid(alpha=.3)
fig.suptitle("上昇スイープ代表1試行 COP変位(AP): 2 Hzローパス波形から0.05 Hzトレンドを除去", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"sweep_cop_detrended.{ext}", dpi=160)
