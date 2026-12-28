"""刺激周波数成分を除去した残差波形(sweep_cop_remove_stim.py)のFFT。除去前(2 Hzローパス・トレンド除去)と比較。
0〜刺激終了を100 Hz補間→平均除去→ハン窓→振幅[mm]。"""
import matplotlib
import numpy as np
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sweep_cop_raw import REP, COND, SOURCE, HERE, cop_raw  # noqa: E402

RATE = 100
lp = butter(4, 2, fs=RATE, output="sos")
tr = butter(4, 0.05, fs=RATE, output="sos")


def amp(sig):
    sig = sig - sig.mean()
    w = np.hanning(len(sig))
    return np.fft.rfftfreq(len(sig), 1 / RATE), np.abs(np.fft.rfft(sig * w)) * 2 / w.sum()


fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
for ax, (s, (date, n, c)) in zip(axes, REP.items()):
    t, x, stim = cop_raw(SOURCE / f"{date}_{s}_{COND}_{n:03}")
    grid = np.arange(np.ceil(t[0] * RATE), np.floor(t[-1] * RATE) + 1) / RATE
    y = np.interp(grid, t, x)
    d = sosfiltfilt(lp, y) - sosfiltfilt(tr, y, padlen=len(y) - 1)
    r = d.copy()
    for blk in stim["frequency_blocks"]:
        f = blk["frequency_hz"]; a, e = blk["analysis_interval_s"]
        k = (grid >= a) & (grid <= e); tk = grid[k]
        A = np.column_stack([np.ones(k.sum()), np.sin(2 * np.pi * f * tk), np.cos(2 * np.pi * f * tk)])
        coef, *_ = np.linalg.lstsq(A, d[k], rcond=None)
        r[k] = d[k] - A[:, 1:] @ coef[1:]
    k = (grid >= 0) & (grid < stim["duration_s"])
    f, a0 = amp(d[k]); _, a1 = amp(r[k])
    ax.plot(f, a0, lw=.9, color="#aab7c2", label="除去前")
    ax.plot(f, a1, lw=1.1, color=c, label="刺激周波数成分を除去後")
    for blk in stim["frequency_blocks"]:
        ax.axvline(blk["frequency_hz"], color="#bc641c", ls=":", lw=.9)
    ax.set(title=f"{s}(試行{n}, {date[4:6]}/{date[6:]})", xlabel="周波数 [Hz]", ylabel="振幅 [mm]", xlim=(0, 1.0))
    ax.grid(alpha=.3); ax.legend()
fig.suptitle("刺激周波数成分を除去した残差のFFT(橙の点線=刺激周波数 0.1〜0.5 Hz, ハン窓)", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"sweep_cop_remove_stim_fft.{ext}", dpi=160)
