"""単一周波数刺激 全試行のCOM(AP)生波形に、0.05 Hzトレンド(4次Butterworthローパス・ゼロ位相)を重ねる。刺激前-3〜-1 sでゼロ点。
使い方: py single_sine_trend.py <周波数> <被験者>"""
import re
import sys
import matplotlib
import numpy as np
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sweep_raw_cop_com import raw_signals  # noqa: E402
from sweep_cop_raw import SOURCE, HERE  # noqa: E402

FREQ = sys.argv[1] if len(sys.argv) > 1 else "0.2"
SUBJ = sys.argv[2] if len(sys.argv) > 2 else "otsubo"
RATE = 100
tr = butter(4, 0.05, fs=RATE, output="sos")
folders = sorted(p for p in SOURCE.iterdir()
                 if re.match(rf"(\d{{8}})_{SUBJ}_pilot_ap_single_sine_20cm_s_{FREQ}hz_15cycles_\d+$", p.name))
fig, axes = plt.subplots(len(folders), 1, figsize=(13, 2.4 * len(folders) + 1), sharex=True, sharey=True, layout="constrained")
for ax, p in zip(np.atleast_1d(axes), folders):
    t, _, com, stim = raw_signals(p)
    g = np.arange(np.ceil(t[0] * RATE), np.floor(t[-1] * RATE) + 1) / RATE
    y = np.interp(g, t, com)
    y = y - y[(g >= -3) & (g < -1)].mean()
    trend = sosfiltfilt(tr, y, padlen=len(y) - 1)
    k = (g >= -3) & (g <= stim["duration_s"])
    ax.plot(g[k], y[k], lw=.5, color="#8ba2b1", label="生波形")
    ax.plot(g[k], trend[k], lw=2, color="#123c6d", label="0.05 Hzトレンド")
    ax.axhline(0, color="#637280", lw=.6)
    ax.set_ylabel(f"試行{int(p.name.split('_')[-1])}\nCOM(AP) [mm]", fontsize=9)
    ax.grid(alpha=.3)
np.atleast_1d(axes)[0].legend(loc="upper left", ncols=2, fontsize=8)
np.atleast_1d(axes)[-1].set(xlabel="刺激開始からの時間 [s]", xlim=(-3, stim["duration_s"]))
date = folders[0].name[4:6] + "/" + folders[0].name[6:8]
fig.suptitle(f"{SUBJ} {date} 単一周波数 {FREQ} Hz COM(AP)の生波形と0.05 Hzトレンド(刺激前でゼロ点)", fontsize=12)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"single_sine_{SUBJ}_{FREQ}hz_trend.{ext}", dpi=120)
