"""otsubo・takato(=suzuki_ta)の視覚刺激代表試行: トレンド除去したCOM(AP)から、各ブロックの刺激周波数f周り(f±0.05 Hz)の成分を除去する。
ベース = 2 Hzローパス − 0.05 Hzトレンド(刺激前-3〜-1 sでゼロ点)。各ブロックで f±BW の帯域除去(2次Butterworth、ゼロ位相)を記録全体にかけ、
そのブロック区間の値だけを採用(遷移区間はそのまま)。"""
import matplotlib
import numpy as np
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sweep_raw_cop_com import raw_signals  # noqa: E402
from sweep_cop_raw import REP, COND, SOURCE, HERE  # noqa: E402

RATE, BW = 100, 0.05
lp = butter(4, 2, fs=RATE, output="sos")
tr = butter(4, 0.05, fs=RATE, output="sos")
fig, axes = plt.subplots(2, 1, figsize=(13, 7), layout="constrained")
for ax, (s, (date, n, col)) in zip(axes, REP.items()):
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
        print(f"{s} {f:g} Hz: RMS {d[k].std():.2f} -> {r[k].std():.2f} mm")
    k = (g >= 0) & (g <= stim["duration_s"])
    ax.plot(g[k], d[k], lw=.8, color="#aab7c2", label="除去前(2 Hzローパス−0.05 Hzトレンド)")
    ax.plot(g[k], r[k], lw=1.1, color=col, label=f"各刺激周波数f±{BW:g} Hzの成分を除去")
    ax.axhline(0, color="#637280", lw=.6)
    for b in stim["frequency_blocks"]:
        a, e = b["analysis_interval_s"]
        ax.axvspan(a, e, color="#f3f5f8", zorder=0)
        ax.text((a + e) / 2, .98, f"{b['frequency_hz']:g} Hz", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    ax.set(title=f"{s}(試行{n}, {date[4:6]}/{date[6:]})", xlabel="刺激開始からの時間 [s]", ylabel="COM変位(AP) [mm]", xlim=(0, stim["duration_s"]))
    ax.grid(alpha=.3); ax.legend(loc="lower left", ncols=2, fontsize=8)
fig.suptitle("視覚刺激代表1試行 COM(AP): 各刺激周波数周りの成分(f±0.05 Hz)を除去した波形", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"sweep_com_band_removed.{ext}", dpi=160)
