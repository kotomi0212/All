"""compare_com_trend.png(生・2 Hzローパス・0.05 Hzトレンド, ゼロ点調整済み)の視覚刺激パネルに、各ブロックの刺激周波数成分を重ねる。
成分: 各ブロック区間で 2 Hzローパス波形に 定数+傾き+sin+cos(周波数f)を最小二乗フィットし、定数+傾き+sin+cos を描く
(=その区間の基線の上に載る刺激周波数成分。基線は元波形の高さのまま)。静止立位パネルは刺激がないので重ねない。"""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import compare_quiet_vs_sweep_com as C  # noqa: E402  (compare_com_*.pngも再生成される)
from sweep_cop_raw import REP, SOURCE, HERE  # noqa: E402
from sweep_raw_cop_com import raw_signals  # noqa: E402

fig, axes = plt.subplots(4, 1, figsize=(13, 12), sharex=True, layout="constrained")
for i, (ax, (title, (t, raw, low, trend), col)) in enumerate(zip(axes, C.data)):
    ax.plot(t, raw, lw=.6, color="#8ba2b1", label="生波形")
    ax.plot(t, low, lw=1.1, color="#bc641c", label="2 Hzローパス(4次・ゼロ位相)")
    ax.plot(t, trend, lw=1.8, color="#123c6d", label="0.05 Hzトレンド")
    if i % 2 == 1:
        s = C.PEOPLE[i // 2][2]
        date, n, _ = REP[s]
        stim = raw_signals(SOURCE / f"{date}_{s}_{C.COND}_{n:03}")[3]
        for j, b in enumerate(stim["frequency_blocks"]):
            f = b["frequency_hz"]; a, e = b["analysis_interval_s"]
            k = (t >= a) & (t <= e); tk = t[k]
            A = np.column_stack([np.ones(k.sum()), tk - tk.mean(), np.sin(2 * np.pi * f * tk), np.cos(2 * np.pi * f * tk)])
            coef, *_ = np.linalg.lstsq(A, low[k], rcond=None)
            ax.plot(tk, A @ coef, lw=2.2, color="#d7191c", label="刺激周波数成分(基線+sin成分)" if j == 0 else None)
            ax.axvspan(a, e, color="#f3f5f8", zorder=0)
            ax.text((a + e) / 2, .02, f"{f:g} Hz ({np.hypot(coef[2], coef[3]):.1f} mm)", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8, color="#d7191c")
    ax.set_title(title)
    ax.set(ylabel="COM変位(AP) [mm]", xlim=(0, 130))
    ax.grid(alpha=.3)
    ax.legend(loc="upper right", ncols=4, fontsize=8)
for top in (0, 2):
    lo = min(a.get_ylim()[0] for a in axes[top:top + 2]); hi = max(a.get_ylim()[1] for a in axes[top:top + 2])
    for a in axes[top:top + 2]:
        a.set_ylim(lo, hi)
axes[-1].set_xlabel("時間 [s]")
fig.suptitle("COM変位(AP) 元の波形(生・2 Hzローパス・トレンド)に各ブロックの刺激周波数成分(赤)を重ねる", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"compare_com_trend_stimcomp.{ext}", dpi=160)
