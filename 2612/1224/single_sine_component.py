"""単一周波数刺激 全試行のCOM(AP)生波形に、刺激周波数(0.2 Hz)の成分を重ねる。
成分 = 0〜刺激終了の全区間で 定数+傾き+sin+cos(周波数f)を最小二乗フィットし、その全体(基線+sin成分)を描く。刺激前-3〜-1 sでゼロ点。
使い方: py single_sine_component.py <周波数> <被験者>"""
import re
import sys
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sweep_raw_cop_com import raw_signals  # noqa: E402
from sweep_cop_raw import SOURCE, HERE  # noqa: E402

FREQ = sys.argv[1] if len(sys.argv) > 1 else "0.2"
SUBJ = sys.argv[2] if len(sys.argv) > 2 else "otsubo"
f0 = float(FREQ)
RATE = 100
folders = sorted(p for p in SOURCE.iterdir()
                 if re.match(rf"(\d{{8}})_{SUBJ}_pilot_ap_single_sine_20cm_s_{FREQ}hz_15cycles_\d+$", p.name))
fig, axes = plt.subplots(len(folders), 1, figsize=(13, 2.4 * len(folders) + 1), sharex=True, sharey=True, layout="constrained")
for ax, p in zip(np.atleast_1d(axes), folders):
    t, _, com, stim = raw_signals(p)
    g = np.arange(np.ceil(t[0] * RATE), np.floor(t[-1] * RATE) + 1) / RATE
    y = np.interp(g, t, com)
    y = y - y[(g >= -3) & (g < -1)].mean()
    k = (g >= 0) & (g <= stim["duration_s"])
    tk = g[k]
    A = np.column_stack([np.ones(k.sum()), tk - tk.mean(), np.sin(2 * np.pi * f0 * tk), np.cos(2 * np.pi * f0 * tk)])
    c, *_ = np.linalg.lstsq(A, y[k], rcond=None)
    amp = np.hypot(c[2], c[3])
    kk = (g >= -3) & (g <= stim["duration_s"])
    ax.plot(g[kk], y[kk], lw=.5, color="#8ba2b1", label="生波形")
    ax.plot(tk, A @ c, lw=2, color="#d7191c", label=f"{FREQ} Hz成分(基線+傾き+sin成分)")
    ax.axhline(0, color="#637280", lw=.6)
    n = int(p.name.split("_")[-1])
    ax.set_ylabel(f"試行{n}\nCOM(AP) [mm]\n{FREQ} Hz成分 {amp:.1f} mm", fontsize=8)
    ax.grid(alpha=.3)
    print(n, f"{amp:.2f} mm")
np.atleast_1d(axes)[0].legend(loc="upper left", ncols=2, fontsize=8)
np.atleast_1d(axes)[-1].set(xlabel="刺激開始からの時間 [s]", xlim=(-3, stim["duration_s"]))
date = folders[0].name[4:6] + "/" + folders[0].name[6:8]
fig.suptitle(f"{SUBJ} {date} 単一周波数 {FREQ} Hz COM(AP)の生波形と{FREQ} Hz成分(刺激前でゼロ点)", fontsize=12)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"single_sine_{SUBJ}_{FREQ}hz_component.{ext}", dpi=120)
