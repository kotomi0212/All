"""同一被験者の「静止立位(12/10)のトレンド除去波形」と「スイープ代表試行のトレンド+刺激周波数成分除去波形」を縦に並べて比較。
takato = suzuki_ta(同一人物)。全パネルでy軸を共通化。"""
import matplotlib
import numpy as np
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import quiet_stance_lowpass2 as Q  # noqa: E402  (load_raw_com, SAVED)
from sweep_cop_raw import REP, COND, SOURCE, HERE, cop_raw  # noqa: E402

RATE = 100
lp = butter(4, 2, fs=RATE, output="sos")
tr = butter(4, 0.05, fs=RATE, output="sos")


def quiet(name):
    folder, = Q.SAVED.glob(f"20261210_{name}_100s_rest_*")
    t, x = Q.load_raw_com(folder)
    x = x - x.mean()
    return t, sosfiltfilt(lp, x) - sosfiltfilt(tr, x, padlen=len(x) - 1)


def sweep(s):
    date, n, _ = REP[s]
    t, x, stim = cop_raw(SOURCE / f"{date}_{s}_{COND}_{n:03}")
    grid = np.arange(np.ceil(t[0] * RATE), np.floor(t[-1] * RATE) + 1) / RATE
    y = np.interp(grid, t, x)
    r = sosfiltfilt(lp, y) - sosfiltfilt(tr, y, padlen=len(y) - 1)
    for b in stim["frequency_blocks"]:
        f = b["frequency_hz"]; a, e = b["analysis_interval_s"]
        k = (grid >= a) & (grid <= e); tk = grid[k]
        A = np.column_stack([np.ones(k.sum()), np.sin(2 * np.pi * f * tk), np.cos(2 * np.pi * f * tk)])
        c, *_ = np.linalg.lstsq(A, r[k], rcond=None)
        r[k] = r[k] - A[:, 1:] @ c[1:]
    k = (grid >= 0) & (grid <= stim["duration_s"])
    return grid[k], r[k]


# (表示名, 静止立位の被験者, スイープの被験者, 色)
PEOPLE = [("otsubo", "otsubo", "otsubo", "#7b5ea7"), ("takato = suzuki_ta", "takato", "suzuki_ta", "#176a78")]
rows = []
for label, q, s, col in PEOPLE:
    rows += [(f"{label}  静止立位(12/10) トレンド除去", *quiet(q), col),
             (f"{label}  スイープ代表試行 トレンド+刺激周波数成分除去", *sweep(s), col)]
lim = 1.05 * max(np.abs(y).max() for _, _, y, _ in rows)
fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True, sharey=True, layout="constrained")
for ax, (title, t, y, col) in zip(axes, rows):
    ax.plot(t, y, lw=1, color=col)
    ax.axhline(0, color="#637280", lw=.6)
    ax.set(title=f"{title}  (RMS {y.std():.2f} mm)", ylabel="COP/COM変位(AP) [mm]", ylim=(-lim, lim), xlim=(0, 130))
    ax.grid(alpha=.3)
axes[-1].set_xlabel("時間 [s]")
fig.suptitle("自然動揺とスイープ残差の波形比較(y軸共通)", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"compare_quiet_vs_sweep_residual.{ext}", dpi=160)
