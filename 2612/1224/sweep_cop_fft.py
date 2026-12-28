"""代表1試行のCOP変位(AP)生波形(0〜刺激終了)のFFT(平均除去・ハン窓・振幅[mm]): suzuki_ta・otsubo."""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sweep_cop_raw import REP, COND, SOURCE, HERE, cop_raw  # noqa: E402

RATE = 100
fig, axes = plt.subplots(2, 2, figsize=(13, 7), layout="constrained")
for col, (s, (date, n, c)) in enumerate(REP.items()):
    t, x, stim = cop_raw(SOURCE / f"{date}_{s}_{COND}_{n:03}")
    grid = np.arange(0, stim["duration_s"], 1 / RATE)
    y = np.interp(grid, t, x)
    y = y - y.mean()
    w = np.hanning(len(y))
    f = np.fft.rfftfreq(len(y), 1 / RATE)
    a = np.abs(np.fft.rfft(y * w)) * 2 / w.sum()
    axes[0, col].plot(grid, y, lw=.8, color=c)
    axes[0, col].set(title=f"{s}(試行{n}, {date[4:6]}/{date[6:]})", xlabel="刺激開始からの時間 [s]",
                     ylabel="COP変位(AP) [mm]", xlim=(0, grid[-1]))
    ax = axes[1, col]
    ax.plot(f, a, lw=.9, color=c)
    ax.axvspan(.1, .5, color="#eef1f5", zorder=0, label="刺激周波数帯 0.1〜0.5 Hz")
    ax.set(xlabel="周波数 [Hz]", ylabel="振幅 [mm]", xlim=(0, 1.0))
    ax.legend(loc="upper right")
    for a_ in axes[:, col]:
        a_.grid(alpha=.3)
fig.suptitle("上昇スイープ代表1試行 COP変位(AP): 上=生波形(0〜刺激終了, 平均除去)  下=FFT(ハン窓)", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"sweep_cop_fft.{ext}", dpi=160)
