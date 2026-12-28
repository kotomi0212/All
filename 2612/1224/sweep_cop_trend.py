"""代表1試行のCOP変位(AP)の生波形に2 Hzローパス・0.05 Hzトレンドを重ねる(suzuki_ta・otsubo)。"""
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
    low = sosfiltfilt(lp, y)
    trend = sosfiltfilt(tr, y, padlen=len(y) - 1)
    k = (grid >= -3) & (grid <= end)
    ax.plot(grid[k], y[k], lw=.7, color="#8ba2b1", label="生波形")
    ax.plot(grid[k], low[k], lw=1.1, color="#bc641c", label="2 Hzローパス(4次・ゼロ位相)")
    ax.plot(grid[k], trend[k], lw=1.8, color="#123c6d", label="0.05 Hzトレンド")
    ax.axhline(0, color="#637280", lw=.6)
    ax.set(title=f"{s}(試行{n}, {date[4:6]}/{date[6:]})", xlabel="刺激開始からの時間 [s]",
           ylabel="COP変位(AP) [mm]", xlim=(-3, end))
    ax.grid(alpha=.3)
    ax.legend(loc="best", ncols=3)
fig.suptitle("上昇スイープ代表1試行 COP変位(AP): 生波形・2 Hzローパス・0.05 Hzトレンド(-3〜-1 sの平均除去のみ)", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"sweep_cop_trend.{ext}", dpi=160)
