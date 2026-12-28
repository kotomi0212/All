"""単一周波数刺激 全試行のCOM(AP)生波形に、刺激周波数(0.2 Hz)の成分を「時間変化するトレンド」として重ねる。
0.2 Hz成分 = 生波形のf±BW(既定±0.05 Hz)のバンドパス(2次Butterworth・ゼロ位相)。振幅・位相が時間とともに変わりうる。
赤 = 0.05 Hzトレンド(基線) + 0.2 Hz成分、橙破線 = 0.2 Hz成分の包絡(Hilbert、基線±包絡)。刺激前-3〜-1 sでゼロ点。
使い方: py single_sine_bandtrend.py <周波数> <被験者>"""
import re
import sys
import matplotlib
import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sweep_raw_cop_com import raw_signals  # noqa: E402
from sweep_cop_raw import SOURCE, HERE  # noqa: E402

FREQ = sys.argv[1] if len(sys.argv) > 1 else "0.2"
SUBJ = sys.argv[2] if len(sys.argv) > 2 else "otsubo"
f0, BW, RATE = float(FREQ), 0.05, 100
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
    trend = sosfiltfilt(tr, y, padlen=len(y) - 1)
    comp = sosfiltfilt(bp, y, padlen=len(y) - 1)
    env = np.abs(hilbert(comp))
    k = (g >= -3) & (g <= stim["duration_s"])
    ax.plot(g[k], y[k], lw=.5, color="#8ba2b1", label="生波形")
    ax.plot(g[k], trend[k], lw=1.6, color="#123c6d", label="0.05 Hzトレンド")
    ax.plot(g[k], (trend + comp)[k], lw=1.8, color="#d7191c", label=f"トレンド+{FREQ} Hz成分(f±{BW:g} Hzバンドパス)")
    ax.plot(g[k], (trend + env)[k], lw=.9, ls="--", color="#bc641c", label="包絡(基線±)")
    ax.plot(g[k], (trend - env)[k], lw=.9, ls="--", color="#bc641c")
    ax.axhline(0, color="#637280", lw=.6)
    n = int(p.name.split("_")[-1])
    m = (g >= 10) & (g <= stim["duration_s"] - 10)
    ax.set_ylabel(f"試行{n}\nCOM(AP) [mm]\n包絡 {env[(g>=10)&(g<=20)].mean():.1f}→{env[(g>=55)&(g<=65)].mean():.1f} mm", fontsize=8)
    ax.grid(alpha=.3)
    print(n, f"包絡(10-20s)={env[(g>=10)&(g<=20)].mean():.2f} mm, 包絡(55-65s)={env[(g>=55)&(g<=65)].mean():.2f} mm")
np.atleast_1d(axes)[0].legend(loc="upper left", ncols=4, fontsize=8)
np.atleast_1d(axes)[-1].set(xlabel="刺激開始からの時間 [s]", xlim=(-3, stim["duration_s"]))
date = folders[0].name[4:6] + "/" + folders[0].name[6:8]
fig.suptitle(f"{SUBJ} {date} 単一周波数 {FREQ} Hz COM(AP): 生波形と、{FREQ} Hz成分をトレンドとして重ねる(縦軸ラベル=包絡の10〜20 s→55〜65 s平均)", fontsize=11)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"single_sine_{SUBJ}_{FREQ}hz_bandtrend.{ext}", dpi=120)
