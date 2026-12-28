"""compare_com_detrended.pngの視覚刺激パネルに、各ブロックの刺激周波数成分(その区間で 定数+sin+cos を最小二乗フィットした sin+cos 成分)を重ねる。
静止立位パネルは刺激がないので成分なし(波形のみ)。"""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import compare_quiet_vs_sweep_com as C  # noqa: E402  (compare_com_*.png も再生成される)
from sweep_cop_raw import REP, COND, SOURCE, HERE  # noqa: E402
from sweep_raw_cop_com import raw_signals  # noqa: E402

PEOPLE = C.PEOPLE
fig, axes = plt.subplots(4, 1, figsize=(13, 12), sharex=True, layout="constrained")
for i, (ax, (title, (t, raw, low, trend), col)) in enumerate(zip(axes, C.data)):
    d = low - trend
    ax.plot(t, d, lw=1, color=col, label="2 Hzローパス − 0.05 Hzトレンド")
    ax.axhline(0, color="#637280", lw=.6)
    if i % 2 == 1:  # 視覚刺激パネル
        s = PEOPLE[i // 2][2]
        date, n, _ = REP[s]
        stim = raw_signals(SOURCE / f"{date}_{s}_{C.COND}_{n:03}")[3]
        for j, b in enumerate(stim["frequency_blocks"]):
            f = b["frequency_hz"]; a, e = b["analysis_interval_s"]
            k = (t >= a) & (t <= e); tk = t[k]
            A = np.column_stack([np.ones(k.sum()), np.sin(2 * np.pi * f * tk), np.cos(2 * np.pi * f * tk)])
            coef, *_ = np.linalg.lstsq(A, d[k], rcond=None)
            ax.plot(tk, A[:, 1:] @ coef[1:], lw=2.2, color="#d7191c", label="刺激周波数成分" if j == 0 else None)
            ax.axvspan(a, e, color="#f3f5f8", zorder=0)
            ax.text((a + e) / 2, .98, f"{f:g} Hz  ({np.hypot(coef[1], coef[2]):.1f} mm)", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8, color="#d7191c")
    ax.set_title(f"{title}  (RMS {d.std():.2f} mm)")
    ax.set(ylabel="COM変位(AP) [mm]", xlim=(0, 130))
    ax.grid(alpha=.3)
    ax.legend(loc="lower left", fontsize=8, ncols=2)
for top in (0, 2):
    lo = min(a.get_ylim()[0] for a in axes[top:top + 2]); hi = max(a.get_ylim()[1] for a in axes[top:top + 2])
    for a in axes[top:top + 2]:
        a.set_ylim(lo, hi)
axes[-1].set_xlabel("時間 [s]")
fig.suptitle("COM変位(AP) トレンド除去波形に各ブロックの刺激周波数成分(赤)を重ねる(括弧内=成分の振幅)", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"compare_com_detrended_stimcomp.{ext}", dpi=160)
