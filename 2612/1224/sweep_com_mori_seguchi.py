"""視覚刺激(スイープ)代表1試行のCOM(AP): mori・seguchi。suzuki_ta・otsuboと同じステップ。
1) 生・2 Hzローパス・0.05 Hzトレンド(刺激前-3〜-1 sでゼロ点調整)に刺激周波数成分を重ねる
2) 2 Hzローパス−0.05 Hzトレンドに刺激周波数成分を重ねる
代表試行は 2611/1223_cop_movie/representative_trials.csv(mori=7, seguchi=105, いずれも12/22)。"""
import matplotlib
import numpy as np
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sweep_raw_cop_com import raw_signals  # noqa: E402
from sweep_cop_raw import COND, SOURCE, HERE  # noqa: E402

RATE = 100
lp = butter(4, 2, fs=RATE, output="sos")
tr = butter(4, 0.05, fs=RATE, output="sos")
PEOPLE = {"mori": ("20261222", 7, "#d44c17"), "seguchi": ("20261222", 105, "#555555")}

data = {}
for s, (date, n, col) in PEOPLE.items():
    t, _, com, stim = raw_signals(SOURCE / f"{date}_{s}_{COND}_{n:03}")
    grid = np.arange(np.ceil(t[0] * RATE), np.floor(t[-1] * RATE) + 1) / RATE
    y = np.interp(grid, t, com)
    y = y - y[(grid >= -3) & (grid < -1)].mean()           # 刺激前の静止立位でゼロ点
    low, trend = sosfiltfilt(lp, y), sosfiltfilt(tr, y, padlen=len(y) - 1)
    k = (grid >= 0) & (grid <= stim["duration_s"])
    data[s] = (grid[k], y[k], low[k], trend[k], stim, n, date, col)


def component(t, sig, blocks, baseline):
    """各ブロックで 定数+(傾き)+sin+cos をフィット。baseline=Trueなら基線込み、Falseならsin+cosのみ。"""
    out = []
    for b in blocks:
        f = b["frequency_hz"]; a, e = b["analysis_interval_s"]
        k = (t >= a) & (t <= e); tk = t[k]
        cols = [np.ones(k.sum()), tk - tk.mean()] if baseline else [np.ones(k.sum())]
        A = np.column_stack(cols + [np.sin(2 * np.pi * f * tk), np.cos(2 * np.pi * f * tk)])
        c, *_ = np.linalg.lstsq(A, sig[k], rcond=None)
        fit = A @ c if baseline else A[:, -2:] @ c[-2:]
        out.append((f, a, e, tk, fit, np.hypot(c[-2], c[-1])))
    return out


for kind in ("trend", "detrended"):
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), layout="constrained")
    for ax, (s, (t, raw, low, trend, stim, n, date, col)) in zip(axes, data.items()):
        if kind == "trend":
            ax.plot(t, raw, lw=.6, color="#8ba2b1", label="生波形")
            ax.plot(t, low, lw=1.1, color="#bc641c", label="2 Hzローパス(4次・ゼロ位相)")
            ax.plot(t, trend, lw=1.8, color="#123c6d", label="0.05 Hzトレンド")
            comps = component(t, low, stim["frequency_blocks"], True)
            ypos, va, ylab = .02, "bottom", "刺激周波数成分(基線+sin成分)"
        else:
            d = low - trend
            ax.plot(t, d, lw=1, color=col, label="2 Hzローパス − 0.05 Hzトレンド")
            ax.axhline(0, color="#637280", lw=.6)
            comps = component(t, d, stim["frequency_blocks"], False)
            ypos, va, ylab = .98, "top", "刺激周波数成分"
        for j, (f, a, e, tk, fit, amp) in enumerate(comps):
            ax.plot(tk, fit, lw=2.2, color="#d7191c", label=ylab if j == 0 else None)
            ax.axvspan(a, e, color="#f3f5f8", zorder=0)
            ax.text((a + e) / 2, ypos, f"{f:g} Hz ({amp:.1f} mm)", transform=ax.get_xaxis_transform(),
                    ha="center", va=va, fontsize=8, color="#d7191c")
            print(kind, s, f"{f:g} Hz", f"{amp:.2f} mm")
        title = f"{s}(試行{n}, {date[4:6]}/{date[6:]})"
        if kind == "detrended":
            title += f"  RMS {d.std():.2f} mm"
        ax.set_title(title)
        ax.set(xlabel="刺激開始からの時間 [s]", ylabel="COM変位(AP) [mm]", xlim=(0, t[-1]))
        ax.grid(alpha=.3)
        ax.legend(loc="upper right" if kind == "trend" else "lower left", ncols=4, fontsize=8)
    fig.suptitle("視覚刺激(スイープ)代表1試行 COM変位(AP): " + (
        "生・2 Hzローパス・トレンド(最初の静止立位でゼロ点)+刺激周波数成分(赤)" if kind == "trend"
        else "トレンド除去波形+刺激周波数成分(赤)"), fontsize=13)
    for ext in ("png", "svg"):
        fig.savefig(HERE / f"sweep_com_mori_seguchi_{kind}.{ext}", dpi=160)
