"""otsubo 12/20 単一周波数刺激 全5試行のCOM(AP)生波形のFFT(0〜1 Hz)。0〜刺激終了を100 Hz補間→平均除去→ハン窓→振幅[mm]。FREQで0.2/0.4 Hz切替。"""
import re
import sys
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sweep_raw_cop_com import raw_signals  # noqa: E402
from sweep_cop_raw import SOURCE, HERE  # noqa: E402

FREQ = sys.argv[1] if len(sys.argv) > 1 else "0.2"
f0 = float(FREQ)
RATE = 100
folders = sorted(p for p in SOURCE.iterdir()
                 if re.match(rf"20261220_otsubo_pilot_ap_single_sine_20cm_s_{FREQ}hz_15cycles_\d+$", p.name))
fig, axes = plt.subplots(len(folders), 1, figsize=(10, 2.2 * len(folders) + 1), sharex=True, sharey=True, layout="constrained")
for ax, p in zip(np.atleast_1d(axes), folders):
    t, _, com, stim = raw_signals(p)
    g = np.arange(0, stim["duration_s"], 1 / RATE)
    y = np.interp(g, t, com)
    y = y - y.mean()
    w = np.hanning(len(y))
    f = np.fft.rfftfreq(len(y), 1 / RATE)
    a = np.abs(np.fft.rfft(y * w)) * 2 / w.sum()
    k = f <= 1.0
    ax.plot(f[k], a[k], lw=1, color="#7b5ea7")
    ax.axvline(f0, color="#bc641c", ls=":", lw=1)
    j = np.argmin(abs(f - f0))
    pk = a[(f > f0 - .02) & (f < f0 + .02)].max()
    ax.set_ylabel(f"試行{int(p.name.split('_')[-1])}\n振幅 [mm]", fontsize=9)
    ax.grid(alpha=.3)
    print(p.name[-3:], f"{f0:g} Hz付近の最大振幅 {pk:.2f} mm")
np.atleast_1d(axes)[-1].set(xlabel="周波数 [Hz]", xlim=(0, 1.0))
fig.suptitle(f"otsubo 12/20 単一周波数 {FREQ} Hz COM(AP)生波形のFFT(0〜1 Hz, 平均除去・ハン窓, 橙点線={FREQ} Hz)", fontsize=12)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"single_sine_{FREQ}hz_fft.{ext}", dpi=140)
