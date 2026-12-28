"""振動中心の描き方イメージ: otsubo スイープ代表試行のCOM(AP)の0.2 Hzブロックを例に、
(a) 1周期移動平均 (b) ピーク・トラフ中点 (c) 窓内正弦波フィットの定数項 を重ねる。"""
import sys
from pathlib import Path
import matplotlib
import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "1224"))
from sweep_raw_cop_com import raw_signals  # noqa: E402
from sweep_cop_raw import REP, COND, SOURCE  # noqa: E402

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
RATE, F = 100, 0.2
T = 1 / F
s = "otsubo"
date, n, _ = REP[s]
t, _, com, _ = raw_signals(SOURCE / f"{date}_{s}_{COND}_{n:03}")
g = np.arange(np.ceil(t[0] * RATE), np.floor(t[-1] * RATE) + 1) / RATE
y = np.interp(g, t, com)
y = y - y[(g >= -3) & (g < -1)].mean()
x = sosfiltfilt(butter(4, 2, fs=RATE, output="sos"), y)  # 2 Hzローパス

# (a) 1周期の移動平均(ゼロ位相)
w = int(round(T * RATE))
ma = np.convolve(x, np.ones(w) / w, mode="same")
# 0.05 Hzトレンド(1224と同じ: 記録全体にゼロ位相4次ローパス)
trend = sosfiltfilt(butter(4, 0.05, fs=RATE, output="sos"), y, padlen=len(y) - 1)
# (b) ピーク・トラフの中点: 隣り合う山と谷の中点を、山・谷の時刻の中間に打ち、補間
pk, _ = find_peaks(x, distance=int(T * RATE * .6), prominence=1)
tr, _ = find_peaks(-x, distance=int(T * RATE * .6), prominence=1)
ext = np.sort(np.concatenate([pk, tr]))
mid_t = (g[ext[:-1]] + g[ext[1:]]) / 2
mid_v = (x[ext[:-1]] + x[ext[1:]]) / 2
# 隣り合う中点をさらに平均(半周期ごとの中点は山/谷の非対称で振動するため)
mid2_t = (mid_t[:-1] + mid_t[1:]) / 2
mid2_v = (mid_v[:-1] + mid_v[1:]) / 2
mid = np.interp(g, mid2_t, mid2_v)
# (c) 1周期窓の正弦波フィット
fit = np.full_like(x, np.nan)
for i in range(w // 2, len(g) - w // 2):
    k = slice(i - w // 2, i + w // 2 + 1)
    tk = g[k]
    A = np.column_stack([np.ones(len(tk)), np.sin(2 * np.pi * F * tk), np.cos(2 * np.pi * F * tk)])
    fit[i] = np.linalg.lstsq(A, x[k], rcond=None)[0][0]

lo, hi = 55, 85
k = (g >= lo) & (g <= hi)
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, sharey=True, layout="constrained")
for ax, c, lab, col in zip(axes, (ma, mid, fit),
                           ("(a) 1周期(5 s)の移動平均", "(b) 山・谷の中点(隣り合う中点をさらに平均)", "(c) 1周期窓の正弦波フィット(定数項)"),
                           ("#d7191c", "#1a9641", "#7b5ea7")):
    ax.plot(g[k], x[k], lw=1, color="#8ba2b1", label="COM(AP) 2 Hzローパス")
    ax.plot(g[k], c[k], lw=2.4, color=col, label="振動中心")
    ax.axhline(0, color="#637280", lw=.5)
    ax.set_title(lab); ax.grid(alpha=.3); ax.legend(loc="upper right", fontsize=8)
    ax.set_ylabel("COM変位(AP) [mm]")
for ax in axes[1:2]:
    ax.plot(g[ext][(g[ext] >= lo) & (g[ext] <= hi)], x[ext][(g[ext] >= lo) & (g[ext] <= hi)], "o", ms=4, color="#444", label="山・谷")
    ax.legend(loc="upper right", fontsize=8)
axes[-1].set_xlabel("時間 [s]"); axes[-1].set_xlim(lo, hi)
fig.suptitle(f"振動中心の描き方(otsubo スイープ代表試行 {n}試行目, 0.2 Hzブロック付近)", fontsize=13)
for ext_ in ("png", "svg"):
    fig.savefig(HERE / f"oscillation_center_demo.{ext_}", dpi=160)

# 追加図: (a)に0.05 Hzトレンドを重ねる
fig, ax = plt.subplots(figsize=(12, 4.5), layout="constrained")
ax.plot(g[k], x[k], lw=1, color="#8ba2b1", label="COM(AP) 2 Hzローパス")
ax.plot(g[k], ma[k], lw=2.4, color="#d7191c", label="(a) 1周期移動平均(振動中心)")
ax.plot(g[k], trend[k], lw=2.4, color="#123c6d", ls="--", label="0.05 Hzトレンド")
ax.axhline(0, color="#637280", lw=.5); ax.grid(alpha=.3); ax.legend(loc="upper right", fontsize=8)
ax.set(xlabel="時間 [s]", ylabel="COM変位(AP) [mm]", xlim=(lo, hi))
ax.set_title(f"振動中心(1周期移動平均) vs 0.05 Hzトレンド  (otsubo {n}試行目)")
for ext_ in ("png", "svg"):
    fig.savefig(HERE / f"oscillation_center_vs_trend.{ext_}", dpi=160)
d = (ma - trend)[k]
print("中心-トレンド: RMS %.2f mm, max|.| %.2f mm" % (d.std(), np.abs(d).max()))
