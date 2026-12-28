"""ゼロ点: 静止立位=記録開始0〜2 s、視覚刺激=刺激前-3〜-1 sの平均。
同一人物(otsubo, takato=suzuki_ta)で、静止立位(12/10)と視覚刺激(スイープ代表試行)のCOM(AP)を縦に並べる。
出力2枚: compare_com_trend (生・2 Hzローパス・0.05 Hzトレンド) / compare_com_detrended (トレンド除去)。
人物ごとに上下でy軸を共通化。処理は quiet_stance_lowpass2.py / sweep_com_trend.py と同じ。"""
import matplotlib
import numpy as np
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import quiet_stance_lowpass2 as Q  # noqa: E402
from sweep_raw_cop_com import raw_signals  # noqa: E402
from sweep_cop_raw import REP, COND, SOURCE, HERE  # noqa: E402

RATE = 100
lp = butter(4, 2, fs=RATE, output="sos")
tr = butter(4, 0.05, fs=RATE, output="sos")


def parts(t, x, base):
    """ゼロ点調整(区間baseの平均を0)後の (時間, 生, 2 Hzローパス, トレンド)。フィルタは線形なので調整はどの段階でも同じ。"""
    x = x - x[base].mean()
    return t, x, sosfiltfilt(lp, x), sosfiltfilt(tr, x, padlen=len(x) - 1)


def quiet(name):
    folder, = Q.SAVED.glob(f"20261210_{name}_100s_rest_*")
    t, x = Q.load_raw_com(folder)
    return parts(t, x, t < 2)  # 記録開始0〜2 sの静止立位でゼロ点


def sweep(s):
    date, n, _ = REP[s]
    t, _, com, stim = raw_signals(SOURCE / f"{date}_{s}_{COND}_{n:03}")
    grid = np.arange(np.ceil(t[0] * RATE), np.floor(t[-1] * RATE) + 1) / RATE
    y = np.interp(grid, t, com)
    k = (grid >= 0) & (grid <= stim["duration_s"])
    # 刺激開始前の静止立位(-3〜-1 s)の平均を0にする。フィルタは記録全体にかけて0〜刺激終了を切り出す
    _, y, low, trend = parts(grid, y, (grid >= -3) & (grid < -1))
    return grid[k], y[k], low[k], trend[k]


PEOPLE = [("otsubo", "otsubo", "otsubo", "#7b5ea7"), ("takato = suzuki_ta", "takato", "suzuki_ta", "#176a78")]
data = []
for label, q, s, col in PEOPLE:
    data.append((f"{label}  静止立位(12/10)", quiet(q), col))
    data.append((f"{label}  視覚刺激(スイープ代表試行, {REP[s][1]}試行目)", sweep(s), col))


def draw(kind):
    fig, axes = plt.subplots(4, 1, figsize=(13, 12), sharex=True, layout="constrained")
    for i, (ax, (title, (t, raw, low, trend), col)) in enumerate(zip(axes, data)):
        if kind == "trend":
            ax.plot(t, raw, lw=.6, color="#8ba2b1", label="生波形")
            ax.plot(t, low, lw=1.1, color="#bc641c", label="2 Hzローパス(4次・ゼロ位相)")
            ax.plot(t, trend, lw=1.8, color="#123c6d", label="0.05 Hzトレンド")
            ax.legend(loc="upper right", ncols=3, fontsize=8)
            ax.set_title(title)
        else:
            d = low - trend
            ax.plot(t, d, lw=1, color=col)
            ax.axhline(0, color="#637280", lw=.6)
            ax.set_title(f"{title}  (RMS {d.std():.2f} mm)")
        ax.set(ylabel="COM変位(AP) [mm]", xlim=(0, 130))
        ax.grid(alpha=.3)
    for top in (0, 2):  # 人物ごとに上下でy軸共通
        lo = min(a.get_ylim()[0] for a in axes[top:top + 2]); hi = max(a.get_ylim()[1] for a in axes[top:top + 2])
        for a in axes[top:top + 2]:
            a.set_ylim(lo, hi)
    axes[-1].set_xlabel("時間 [s]")
    name = "compare_com_trend" if kind == "trend" else "compare_com_detrended"
    fig.suptitle("COM変位(AP) 静止立位 vs 視覚刺激: " + ("生・2 Hzローパス・0.05 Hzトレンド(各試行の最初の静止立位でゼロ点調整)" if kind == "trend"
                 else "2 Hzローパスから0.05 Hzトレンドを除去"), fontsize=13)
    for ext in ("png", "svg"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=160)


draw("trend")
draw("detrended")
