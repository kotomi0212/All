"""トレンド除去済みCOP変位(AP)から、各周波数ブロックの刺激周波数成分(正弦波)をブロックごとに除去する。
各ブロックの解析区間で 定数+sin+cos を最小二乗フィットし、sin+cos成分(刺激周波数f)だけを引く。区間外(遷移区間)はそのまま。"""
import matplotlib
import numpy as np
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sweep_cop_raw import REP, COND, SOURCE, HERE, cop_raw  # noqa: E402

RATE = 100
lp = butter(4, 2, fs=RATE, output="sos")
tr = butter(4, 0.05, fs=RATE, output="sos")
fig, axes = plt.subplots(2, 1, figsize=(13, 7), layout="constrained")
for ax, (s, (date, n, c)) in zip(axes, REP.items()):
    t, x, stim = cop_raw(SOURCE / f"{date}_{s}_{COND}_{n:03}")
    end = stim["duration_s"]
    grid = np.arange(np.ceil(t[0] * RATE), np.floor(t[-1] * RATE) + 1) / RATE
    y = np.interp(grid, t, x)
    d = sosfiltfilt(lp, y) - sosfiltfilt(tr, y, padlen=len(y) - 1)
    r = d.copy()
    for blk in stim["frequency_blocks"]:
        f = blk["frequency_hz"]
        a, e = blk["analysis_interval_s"]
        k = (grid >= a) & (grid <= e)
        tk = grid[k]
        A = np.column_stack([np.ones(k.sum()), np.sin(2 * np.pi * f * tk), np.cos(2 * np.pi * f * tk)])
        coef, *_ = np.linalg.lstsq(A, d[k], rcond=None)
        r[k] = d[k] - A[:, 1:] @ coef[1:]
        ax.axvspan(a, e, color="#eef1f5", zorder=0)
        ax.text((a + e) / 2, .98, f"{f:g} Hz", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9)
        print(f"{s} {f:g} Hz: 除去した振幅 {np.hypot(coef[1], coef[2]):.2f} mm, "
              f"RMS {d[k].std():.2f} -> {r[k].std():.2f} mm")
    k = (grid >= 0) & (grid <= end)
    ax.plot(grid[k], d[k], lw=.8, color="#aab7c2", label="除去前(2 Hzローパス・トレンド除去)")
    ax.plot(grid[k], r[k], lw=1.1, color=c, label="刺激周波数成分を除去")
    ax.axhline(0, color="#637280", lw=.6)
    ax.set(title=f"{s}(試行{n}, {date[4:6]}/{date[6:]})", xlabel="刺激開始からの時間 [s]",
           ylabel="COP変位(AP) [mm]", xlim=(0, end))
    ax.grid(alpha=.3)
    ax.legend(loc="lower left", ncols=2)
fig.suptitle("上昇スイープ代表1試行 COP変位(AP): 各ブロックの刺激周波数成分を除去(灰=除去前)", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"sweep_cop_remove_stim.{ext}", dpi=160)
