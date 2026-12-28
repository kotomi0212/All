"""単一周波数刺激 0.2 Hz成分(f±0.05 Hzバンドパス)を除いた波形の試行平均(被験者ごと、4段)。
薄線 = 各試行、太線 = 試行平均(2 Hzローパス)、帯 = ±1 SD、点線 = 平均の0.05 Hzトレンド。
使い方: py single_sine_bandremoved_mean.py <周波数>"""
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
SUBJS = ["otsubo", "mura", "kai", "seguchi"]
f0, BW, RATE = float(FREQ), 0.05, 100
lp = butter(4, 2, fs=RATE, output="sos")
tr = butter(4, 0.05, fs=RATE, output="sos")
bp = butter(2, [f0 - BW, f0 + BW], btype="bandpass", fs=RATE, output="sos")

fig, axes = plt.subplots(len(SUBJS), 1, figsize=(13, 2.8 * len(SUBJS) + 1), sharex=True, layout="constrained")
for ax, subj in zip(axes, SUBJS):
    folders = sorted(p for p in SOURCE.iterdir()
                     if re.match(rf"(\d{{8}})_{subj}_pilot_ap_single_sine_20cm_s_{FREQ}hz_15cycles_\d+$", p.name))
    rs, dur = [], None
    for p in folders:
        t, _, com, stim = raw_signals(p)
        g = np.arange(np.ceil(t[0] * RATE), np.floor(t[-1] * RATE) + 1) / RATE
        y = np.interp(g, t, com)
        y = y - y[(g >= -3) & (g < -1)].mean()
        r = y - sosfiltfilt(bp, y, padlen=len(y) - 1)
        dur = stim["duration_s"]
        gg = np.arange(-3 * RATE, int(dur * RATE) + 1) / RATE
        rs.append(np.interp(gg, g, sosfiltfilt(lp, r)))
    rs = np.array(rs)
    m, sd = rs.mean(0), rs.std(0)
    mt = sosfiltfilt(tr, m, padlen=len(m) - 1)
    for x in rs:
        ax.plot(gg, x, lw=.5, color="#c3ccd4")
    ax.fill_between(gg, m - sd, m + sd, color="#7b5ea7", alpha=.2, label="±1 SD")
    ax.plot(gg, m, lw=1.6, color="#7b5ea7", label=f"試行平均 (n={len(rs)})")
    ax.plot(gg, mt, lw=1.4, ls=":", color="#123c6d", label="平均の0.05 Hzトレンド")
    ax.axhline(0, color="#637280", lw=.6)
    k = (gg >= 5) & (gg <= dur - 5)
    ind = np.mean([(x - sosfiltfilt(tr, x, padlen=len(x) - 1))[k].std() for x in rs])
    avg = (m - mt)[k].std()
    ax.set_ylabel(f"{subj}\nCOM(AP) [mm]\nRMS 個別{ind:.1f}→平均{avg:.1f}", fontsize=8)
    ax.grid(alpha=.3)
    print(subj, f"n={len(rs)} RMS(トレンド除去, 5〜{dur-5:.0f} s) 個別平均 {ind:.2f} → 試行平均 {avg:.2f} mm")
axes[0].legend(loc="upper left", ncols=3, fontsize=8)
axes[-1].set(xlabel="刺激開始からの時間 [s]", xlim=(-3, dur))
fig.suptitle(f"単一周波数 {FREQ} Hz: {FREQ} Hz成分(f±{BW:g} Hz)を除いた波形(2 Hzローパス)の試行平均 ±1 SD", fontsize=10)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"single_sine_{FREQ}hz_bandremoved_mean.{ext}", dpi=120)
