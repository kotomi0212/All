"""代表1試行のCOP変位(AP)生波形と、0.05 Hzトレンド除去波形の重ね図(波形・FFT): suzuki_ta・otsubo."""
import matplotlib
import numpy as np
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sweep_cop_raw import REP, COND, SOURCE, HERE, cop_raw  # noqa: E402

RATE = 100
SOS = butter(4, 0.05, btype="low", fs=RATE, output="sos")


def amp(y):
    w = np.hanning(len(y))
    return np.fft.rfftfreq(len(y), 1 / RATE), np.abs(np.fft.rfft(y * w)) * 2 / w.sum()


fig, axes = plt.subplots(2, 2, figsize=(13, 7), layout="constrained")
for col, (s, (date, n, c)) in enumerate(REP.items()):
    t, x, stim = cop_raw(SOURCE / f"{date}_{s}_{COND}_{n:03}")
    grid = np.arange(0, stim["duration_s"], 1 / RATE)
    y = np.interp(grid, t, x)
    y = y - y.mean()
    trend = sosfiltfilt(SOS, y, padlen=len(y) - 1)
    d = y - trend
    ax = axes[0, col]
    ax.plot(grid, y, lw=.8, color="#8ba2b1", label="生波形")
    ax.plot(grid, trend, lw=1.6, color="#123c6d", label="0.05 Hzトレンド")
    ax.plot(grid, d, lw=.9, color=c, label="トレンド除去後")
    ax.set(title=f"{s}(試行{n}, {date[4:6]}/{date[6:]})", xlabel="刺激開始からの時間 [s]",
           ylabel="COP変位(AP) [mm]", xlim=(0, grid[-1]))
    ax.legend(loc="lower left", ncols=3, fontsize=8)
    ax = axes[1, col]
    ax.axvspan(.1, .5, color="#eef1f5", zorder=0)
    ax.plot(*amp(y), lw=.9, color="#8ba2b1", label="生波形")
    ax.plot(*amp(d), lw=1, color=c, label="トレンド除去後")
    ax.set(xlabel="周波数 [Hz]", ylabel="振幅 [mm]", xlim=(0, 1.0))
    ax.legend(loc="upper right")
    for a in axes[:, col]:
        a.grid(alpha=.3)
fig.suptitle("上昇スイープ代表1試行 COP変位(AP): 生波形と0.05 Hzトレンド除去後(灰帯=刺激周波数帯 0.1〜0.5 Hz)", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"sweep_cop_fft_detrend.{ext}", dpi=160)
