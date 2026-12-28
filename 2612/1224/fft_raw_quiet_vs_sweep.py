"""同じ4つ(otsubo/takato=suzuki_taの静止立位と視覚刺激代表試行)の、フィルタなし生波形COM(AP)のFFT(0〜10 Hz)。
平均除去・ハン窓・振幅[mm]。静止立位は100 s(90 Hz補間)、視覚刺激は0〜刺激終了(約130 s, 100 Hz補間)。"""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import quiet_stance_lowpass2 as Q  # noqa: E402
from sweep_raw_cop_com import raw_signals  # noqa: E402
from sweep_cop_raw import REP, COND, SOURCE, HERE  # noqa: E402

RATE = 100


def amp(sig, fs):
    sig = sig - sig.mean()
    w = np.hanning(len(sig))
    return np.fft.rfftfreq(len(sig), 1 / fs), np.abs(np.fft.rfft(sig * w)) * 2 / w.sum()


def quiet_raw(name):
    folder, = Q.SAVED.glob(f"20261210_{name}_100s_rest_*")
    return Q.load_raw_com(folder)[1], Q.RATE


def sweep_raw(s):
    date, n, _ = REP[s]
    t, _, com, stim = raw_signals(SOURCE / f"{date}_{s}_{COND}_{n:03}")
    g = np.arange(0, stim["duration_s"], 1 / RATE)
    return np.interp(g, t, com), stim


PEOPLE = [("otsubo", "otsubo", "otsubo", "#7b5ea7"), ("takato = suzuki_ta", "takato", "suzuki_ta", "#176a78")]
fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
for row, (label, q, s, col) in zip(axes, PEOPLE):
    xq, fsq = quiet_raw(q)
    xs, stim = sweep_raw(s)
    f1, a1 = amp(xq, fsq); f2, a2 = amp(xs, RATE)
    row[0].plot(f1, a1, lw=.8, color=col); row[0].set_title(f"{label}  静止立位(12/10)  生波形")
    row[1].plot(f2, a2, lw=.8, color=col); row[1].set_title(f"{label}  視覚刺激(試行{REP[s][1]})  生波形")
    for b in stim["frequency_blocks"]:
        row[1].axvline(b["frequency_hz"], color="#bc641c", ls=":", lw=.8)
    lo = 0
    hi = 1.5 * max(a1[(f1 > .05) & (f1 <= 10)].max(), a2[(f2 > .05) & (f2 <= 10)].max())
    for ax in row:
        ax.set(xlim=(0, 10), ylim=(lo, hi), xlabel="周波数 [Hz]", ylabel="振幅 [mm]")
        ax.grid(alpha=.3)
        ax.axvline(2, color="#637280", ls="--", lw=.7)
fig.suptitle("COM(AP) 生波形のFFT(0〜10 Hz, 平均除去・ハン窓)  灰破線=2 Hz  橙点線=刺激周波数", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"fft_raw_quiet_vs_sweep.{ext}", dpi=160)
