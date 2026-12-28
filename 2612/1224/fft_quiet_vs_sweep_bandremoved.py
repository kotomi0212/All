"""同じ人で並べるFFT: 左=静止立位(12/10)のトレンド除去波形、右=視覚刺激代表試行の「トレンド除去+各刺激周波数f±0.05 Hz成分除去」波形。
全てCOM(AP)、平均除去・ハン窓・振幅[mm]。視覚刺激は0〜刺激終了(約130 s)、静止立位は100 s。人物ごとに縦軸を共通化。"""
import matplotlib
import numpy as np
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import quiet_stance_lowpass2 as Q  # noqa: E402  (load_raw_com, SAVED)
from sweep_raw_cop_com import raw_signals  # noqa: E402
from sweep_cop_raw import REP, COND, SOURCE, HERE  # noqa: E402

RATE, BW = 100, 0.05
lp = butter(4, 2, fs=RATE, output="sos")
tr = butter(4, 0.05, fs=RATE, output="sos")


def amp(sig, fs):
    sig = sig - sig.mean()
    w = np.hanning(len(sig))
    return np.fft.rfftfreq(len(sig), 1 / fs), np.abs(np.fft.rfft(sig * w)) * 2 / w.sum()


def quiet_detrended(name):
    folder, = Q.SAVED.glob(f"20261210_{name}_100s_rest_*")
    t, x = Q.load_raw_com(folder)
    x = x - x.mean()
    return sosfiltfilt(lp, x) - sosfiltfilt(tr, x, padlen=len(x) - 1), Q.RATE


def sweep_removed(s):
    date, n, _ = REP[s]
    t, _, com, stim = raw_signals(SOURCE / f"{date}_{s}_{COND}_{n:03}")
    g = np.arange(np.ceil(t[0] * RATE), np.floor(t[-1] * RATE) + 1) / RATE
    y = np.interp(g, t, com)
    y = y - y[(g >= -3) & (g < -1)].mean()
    d = sosfiltfilt(lp, y) - sosfiltfilt(tr, y, padlen=len(y) - 1)
    r = d.copy()
    for b in stim["frequency_blocks"]:
        f = b["frequency_hz"]; a, e = b["analysis_interval_s"]
        sos = butter(2, [f - BW, f + BW], btype="bandstop", fs=RATE, output="sos")
        k = (g >= a) & (g <= e)
        r[k] = sosfiltfilt(sos, d)[k]
    k = (g >= 0) & (g < stim["duration_s"])
    return d[k], r[k], stim


PEOPLE = [("otsubo", "otsubo", "otsubo", "#7b5ea7"), ("takato = suzuki_ta", "takato", "suzuki_ta", "#176a78")]
fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
for row, (label, q, s, col) in zip(axes, PEOPLE):
    xq, fsq = quiet_detrended(q)
    d, r, stim = sweep_removed(s)
    f1, a1 = amp(xq, fsq)
    f2, a2 = amp(r, RATE); _, a2_before = amp(d, RATE)
    row[0].plot(f1, a1, lw=1, color=col)
    row[0].set_title(f"{label}  静止立位(12/10)  トレンド除去")
    row[1].plot(f2, a2_before, lw=.8, color="#aab7c2", label="除去前(トレンド除去のみ)")
    row[1].plot(f2, a2, lw=1.1, color=col, label="各刺激周波数f±0.05 Hz成分を除去後")
    for b in stim["frequency_blocks"]:
        row[1].axvline(b["frequency_hz"], color="#bc641c", ls=":", lw=.9)
    row[1].set_title(f"{label}  視覚刺激(試行{REP[s][1]})  トレンド除去+刺激周波数周り除去")
    row[1].legend(loc="upper right", fontsize=8)
    ymax = 1.05 * max(a1[(f1 > .05) & (f1 <= 1)].max(), a2_before[(f2 > .05) & (f2 <= 1)].max())
    for ax in row:
        ax.set(xlim=(0, 1.0), ylim=(0, ymax), xlabel="周波数 [Hz]", ylabel="振幅 [mm]")
        ax.grid(alpha=.3)
fig.suptitle("COM(AP)のFFT: 自然動揺(トレンド除去) vs 視覚刺激(トレンド除去+刺激周波数周り除去)  橙点線=刺激周波数", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"fft_quiet_vs_sweep_bandremoved.{ext}", dpi=160)
