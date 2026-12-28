"""単一周波数刺激 全試行のCOM(AP)から、刺激周波数(0.2 Hz)成分(f±0.05 Hzバンドパス、時間変化する成分)を除いた波形。
薄線 = 生波形−0.2 Hz成分、太線 = それの2 Hzローパス、点線 = 0.05 Hzトレンド(成分除去後の波形から計算)。刺激前-3〜-1 sでゼロ点。
使い方: py single_sine_bandremoved.py <周波数> <被験者>"""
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
f0, BW, RATE = float(FREQ), 0.05, 100
lp = butter(4, 2, fs=RATE, output="sos")
tr = butter(4, 0.05, fs=RATE, output="sos")
bp = butter(2, [f0 - BW, f0 + BW], btype="bandpass", fs=RATE, output="sos")
folders = sorted(p for p in SOURCE.iterdir()
                 if re.match(rf"(\d{{8}})_{SUBJ}_pilot_ap_single_sine_20cm_s_{FREQ}hz_15cycles_\d+$", p.name))
fig, axes = plt.subplots(len(folders), 1, figsize=(13, 2.4 * len(folders) + 1), sharex=True, sharey=True, layout="constrained")
for ax, p in zip(np.atleast_1d(axes), folders):
    t, _, com, stim = raw_signals(p)
    g = np.arange(np.ceil(t[0] * RATE), np.floor(t[-1] * RATE) + 1) / RATE
    y = np.interp(g, t, com)
    y = y - y[(g >= -3) & (g < -1)].mean()
    comp = sosfiltfilt(bp, y, padlen=len(y) - 1)
    r = y - comp
    rl = sosfiltfilt(lp, r)
    rt = sosfiltfilt(tr, r, padlen=len(r) - 1)
    k = (g >= -3) & (g <= stim["duration_s"])
    ax.plot(g[k], r[k], lw=.5, color="#aab7c2", label=f"生波形 − {FREQ} Hz成分")
    ax.plot(g[k], rl[k], lw=1.3, color="#7b5ea7", label="その2 Hzローパス")
    ax.plot(g[k], rt[k], lw=1.4, ls=":", color="#123c6d", label="0.05 Hzトレンド")
    ax.axhline(0, color="#637280", lw=.6)
    n = int(p.name.split("_")[-1])
    m = (g >= 5) & (g <= stim["duration_s"] - 5)
    before = (sosfiltfilt(lp, y) - sosfiltfilt(tr, y, padlen=len(y) - 1))[m].std()
    after = (rl - rt)[m].std()
    ax.set_ylabel(f"試行{n}\nCOM(AP) [mm]\nRMS {before:.1f}→{after:.1f}", fontsize=8)
    ax.grid(alpha=.3)
    print(n, f"RMS(2Hz LP−0.05Hz trend, 5〜70 s) {before:.2f} → {after:.2f} mm")
np.atleast_1d(axes)[0].legend(loc="upper left", ncols=3, fontsize=8)
np.atleast_1d(axes)[-1].set(xlabel="刺激開始からの時間 [s]", xlim=(-3, stim["duration_s"]))
date = folders[0].name[4:6] + "/" + folders[0].name[6:8]
fig.suptitle(f"{SUBJ} {date} 単一周波数 {FREQ} Hz COM(AP): {FREQ} Hz成分(f±{BW:g} Hz)を除いた波形(縦軸ラベルRMS=トレンド除去後の2 Hz波形、5〜70 s、除去前→後 [mm])", fontsize=10)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"single_sine_{SUBJ}_{FREQ}hz_bandremoved.{ext}", dpi=120)
