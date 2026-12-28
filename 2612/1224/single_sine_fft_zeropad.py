"""単一周波数刺激 全試行のCOM(AP)生波形のFFT(0〜1 Hz)と、その試行平均(最下段)。
各試行: 0〜刺激終了を100 Hz補間→平均除去→矩形窓+ゼロ詰め16倍(刺激は整数周期)→振幅[mm]。灰=ハン窓(従来)。
最下段: 太線=波形を試行平均してからFFT(刺激に位相同期した成分だけが残る)、破線=各試行の振幅スペクトルの平均(位相を無視)。
使い方: py single_sine_fft_zeropad.py <周波数 0.2|0.4> <被験者 otsubo|mura|kai|seguchi>"""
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
Y, names = [], []
for p in folders:
    t, _, com, stim = raw_signals(p)
    g = np.arange(0, stim["duration_s"], 1 / RATE)
    y = np.interp(g, t, com)
    Y.append(y - y.mean()); names.append(int(p.name.split("_")[-1]))
n = min(len(y) for y in Y)
Y = np.array([y[:n] for y in Y])
NFFT = 16 * n
f = np.fft.rfftfreq(n, 1 / RATE); fz = np.fft.rfftfreq(NFFT, 1 / RATE)
w = np.hanning(n)
hann = np.abs(np.fft.rfft(Y * w, axis=1)) * 2 / w.sum()
rect = np.abs(np.fft.rfft(Y, NFFT, axis=1)) * 2 / n
mean_wave = np.abs(np.fft.rfft(Y.mean(0), NFFT)) * 2 / n     # 波形平均→FFT
mean_amp = rect.mean(0)                                       # 振幅スペクトルの平均
k = f <= 1.0; kz = fz <= 1.0


def peak(a):
    m = (fz > f0 - .02) & (fz < f0 + .02)
    return a[m].max()


fig, axes = plt.subplots(len(Y) + 1, 1, figsize=(10, 2.2 * (len(Y) + 1) + 1), sharex=True, sharey=True, layout="constrained")
for ax, i, h, r in zip(axes[:-1], names, hann, rect):
    ax.plot(f[k], h[k], lw=.8, color="#aab7c2", label="ハン窓(従来)")
    ax.plot(fz[kz], r[kz], lw=1, color="#7b5ea7", label="矩形窓+ゼロ詰め16倍")
    ax.set_ylabel(f"試行{i}\n振幅 [mm]", fontsize=9)
    print(i, f"{f0:g} Hz付近の最大振幅 {peak(r):.2f} mm")
ax = axes[-1]
ax.plot(fz[kz], mean_amp[kz], lw=1, ls="--", color="#637280", label="各試行の振幅スペクトルの平均")
ax.plot(fz[kz], mean_wave[kz], lw=1.8, color="#d7191c", label="波形を試行平均→FFT")
ax.set_ylabel(f"平均(n={len(Y)})\n振幅 [mm]", fontsize=9, fontweight="bold")
ax.set_facecolor("#f6f8fa")
print(f"平均: 波形平均→FFT {peak(mean_wave):.2f} mm / 振幅平均 {peak(mean_amp):.2f} mm")
for a in axes:
    a.axvline(f0, color="#bc641c", ls=":", lw=1)
    a.grid(alpha=.3)
axes[0].legend(loc="upper right", fontsize=8)
ax.legend(loc="upper right", fontsize=8)
ax.set(xlabel="周波数 [Hz]", xlim=(0, 1.0))
date = folders[0].name[4:6] + "/" + folders[0].name[6:8]
fig.suptitle(f"{SUBJ} {date} 単一周波数 {FREQ} Hz COM(AP)生波形のFFT(0〜1 Hz, 平均除去, 橙点線={FREQ} Hz)", fontsize=12)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"single_sine_{SUBJ}_{FREQ}hz_fft_zeropad.{ext}", dpi=140)
