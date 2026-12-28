"""視覚刺激(スイープ)代表1試行のCOM(AP)の生波形に2 Hzローパス・0.05 Hzトレンドを重ねる(quiet_stance_lowpass2.pyの視覚刺激版)。
COM推定・ローパス・トレンドは静止立位と同じ。平均除去のみ(区間: 0〜刺激終了)。"""
import matplotlib
import numpy as np
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sweep_raw_cop_com import raw_signals  # noqa: E402  (図も再生成される)
from sweep_cop_raw import REP, COND, SOURCE, HERE  # noqa: E402

RATE = 100
lp = butter(4, 2, fs=RATE, output="sos")
tr = butter(4, 0.05, fs=RATE, output="sos")
fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), layout="constrained")
for ax, (s, (date, n, col)) in zip(axes, REP.items()):
    t, _, com, stim = raw_signals(SOURCE / f"{date}_{s}_{COND}_{n:03}")
    end = stim["duration_s"]
    grid = np.arange(np.ceil(t[0] * RATE), np.floor(t[-1] * RATE) + 1) / RATE
    y = np.interp(grid, t, com)
    k = (grid >= 0) & (grid <= end)
    y = y - y[k].mean()
    ax.plot(grid[k], y[k], lw=.6, color="#8ba2b1", label="生波形")
    ax.plot(grid[k], sosfiltfilt(lp, y)[k], lw=1.1, color="#bc641c", label="2 Hzローパス(4次・ゼロ位相)")
    ax.plot(grid[k], sosfiltfilt(tr, y, padlen=len(y) - 1)[k], lw=1.8, color="#123c6d", label="0.05 Hzトレンド")
    ax.set(title=f"{s}(試行{n}, {date[4:6]}/{date[6:]})", xlabel="刺激開始からの時間 [s]",
           ylabel="COM変位(AP) [mm]", xlim=(0, end))
    ax.grid(alpha=.3)
    ax.legend(loc="upper right", ncols=3)
fig.suptitle("視覚刺激(スイープ)代表1試行 COM変位(AP)の生波形・2 Hzローパス・0.05 Hzトレンド(平均除去のみ)", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"sweep_com_trend.{ext}", dpi=160)
