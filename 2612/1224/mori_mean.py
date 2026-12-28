"""mori 12/22 0.1→0.5 Hz上昇スイープ 全10試行のCOM(AP)の試行平均(時間軸は刺激開始で揃える)。
各試行: 刺激前-3〜-1 sでゼロ点 → 2 Hzローパス・0.05 Hzトレンド(visual_all.pyと同じ)。平均はフィルタ後の波形を試行方向に平均(線形なのでトレンド除去と順序は無関係)。"""
import matplotlib
import numpy as np
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sweep_raw_cop_com import raw_signals  # noqa: E402
from sweep_cop_raw import COND, SOURCE, HERE  # noqa: E402

RATE = 100
lp = butter(4, 2, fs=RATE, output="sos")
tr = butter(4, 0.05, fs=RATE, output="sos")
grid_out = np.arange(0, 129.9, 1 / RATE)
low_all, trend_all, raw_all = [], [], []
for n in range(1, 11):
    t, _, com, stim = raw_signals(SOURCE / f"20261222_mori_{COND}_{n:03}")
    g = np.arange(np.ceil(t[0] * RATE), np.floor(t[-1] * RATE) + 1) / RATE
    y = np.interp(g, t, com)
    y = y - y[(g >= -3) & (g < -1)].mean()
    low, trend = sosfiltfilt(lp, y), sosfiltfilt(tr, y, padlen=len(y) - 1)
    raw_all.append(np.interp(grid_out, g, y)); low_all.append(np.interp(grid_out, g, low)); trend_all.append(np.interp(grid_out, g, trend))
raw_all, low_all, trend_all = map(np.array, (raw_all, low_all, trend_all))
det_all = low_all - trend_all
blocks = stim["frequency_blocks"]

fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True, layout="constrained")
ax = axes[0]
for y in low_all:
    ax.plot(grid_out, y, lw=.5, color="#c9d3db")
ax.plot(grid_out, raw_all.mean(0), lw=.6, color="#8ba2b1", label="生波形の試行平均")
ax.plot(grid_out, low_all.mean(0), lw=1.3, color="#bc641c", label="2 Hzローパスの試行平均")
ax.plot(grid_out, trend_all.mean(0), lw=2, color="#123c6d", label="0.05 Hzトレンドの試行平均")
ax.set(ylabel="COM変位(AP) [mm]", title="生・2 Hzローパス・トレンド(薄い灰=各試行の2 Hzローパス)")
ax.legend(loc="upper right", ncols=3, fontsize=8)
ax = axes[1]
m, sd = det_all.mean(0), det_all.std(0, ddof=1)
ax.fill_between(grid_out, m - sd, m + sd, color="#f2c3a8", lw=0, label="±1 SD(試行間)")
ax.plot(grid_out, m, lw=1.3, color="#d44c17", label="試行平均(2 Hzローパス−0.05 Hzトレンド)")
ax.axhline(0, color="#637280", lw=.6)
ax.set(ylabel="COM変位(AP) [mm]", xlabel="刺激開始からの時間 [s]", title="トレンド除去の試行平均", xlim=(0, 129.9))
ax.legend(loc="upper right", ncols=2, fontsize=8)
for a in axes:
    a.grid(alpha=.3)
    for b in blocks:
        a.axvspan(*b["analysis_interval_s"], color="#f3f5f8", zorder=0)
fig.suptitle("mori 12/22 0.1→0.5 Hzスイープ 全10試行の平均(COM(AP), 刺激前でゼロ点)", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"mori_mean.{ext}", dpi=160)
np.savetxt(HERE / "mori_mean.csv", np.column_stack([grid_out, raw_all.mean(0), low_all.mean(0), trend_all.mean(0), m, sd]),
           delimiter=",", header="time_s,raw_mean_mm,lowpass2hz_mean_mm,trend_mean_mm,detrended_mean_mm,detrended_sd_mm", comments="", fmt="%.5f")
print("RMS trial-mean detrended %.2f mm ; mean of individual RMS %.2f mm ; mean SD %.2f" % (m.std(), det_all.std(1).mean(), sd.mean()))
