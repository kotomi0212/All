"""静止立位(12/10, 100 s)の「2 Hzローパス−0.05 Hzトレンド」波形のFFT(平均除去・ハン窓・振幅[mm])。トレンド除去前と比較。"""
import matplotlib
import numpy as np
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quiet_stance_lowpass2 import load_raw_com, SAVED, RATE, HERE  # noqa: E402

lp = butter(4, 2, fs=RATE, output="sos")
tr = butter(4, 0.05, fs=RATE, output="sos")


def amp(sig):
    sig = sig - sig.mean()
    w = np.hanning(len(sig))
    return np.fft.rfftfreq(len(sig), 1 / RATE), np.abs(np.fft.rfft(sig * w)) * 2 / w.sum()


fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
for ax, name in zip(axes, ["kamiya", "otsubo", "takato"]):
    folder, = SAVED.glob(f"20261210_{name}_100s_rest_*")
    t, x = load_raw_com(folder)
    x = x - x.mean()
    low = sosfiltfilt(lp, x)
    det = low - sosfiltfilt(tr, x, padlen=len(x) - 1)
    f, a0 = amp(low); _, a1 = amp(det)
    ax.plot(f, a0, lw=.9, color="#aab7c2", label="トレンド除去前(2 Hzローパス)")
    ax.plot(f, a1, lw=1.1, color="#bc641c", label="トレンド除去後")
    ax.axvline(.05, color="#123c6d", ls=":", lw=.9)
    ax.set(title=name, xlabel="周波数 [Hz]", ylabel="振幅 [mm]", xlim=(0, 1.0))
    ax.grid(alpha=.3); ax.legend(fontsize=8)
fig.suptitle("静止立位(12/10, 100 s) トレンド除去波形のFFT(青点線=0.05 Hz, ハン窓)", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"quiet_stance_detrended_fft.{ext}", dpi=160)
