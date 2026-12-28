"""被験者1(mura) 0.2 Hz視覚刺激(試行1)のCOP(AP)生波形から、0.05 Hzトレンドと0.2 Hz付近(0.15〜0.25 Hz)の成分を両方除去する."""
from pathlib import Path

import matplotlib
import numpy as np
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
src = (HERE / "mura_visual_cop_5figs.py").read_text(encoding="utf-8").split("sos_tr = butter")[0]
ns = {"__file__": str(HERE / "mura_visual_cop_5figs.py")}
exec(compile(src, "vis", "exec"), ns)
RATE, ORANGE = ns["RATE"], ns["ORANGE"]
hz, name, trial = ns["CASES"][0]
g, ap, ml, dur = ns["load"](name)
k = (g >= 0) & (g <= dur)
t, x = g[k], ap[k]
pad = len(x) - 1
trend = sosfiltfilt(butter(4, 0.05, btype="low", fs=RATE, output="sos"), x, padlen=pad)
band = sosfiltfilt(butter(2, [0.15, 0.25], btype="band", fs=RATE, output="sos"), x - x.mean(), padlen=pad)
res = x - trend - band

fig, ax = plt.subplots(figsize=(13, 4), layout="constrained")
ax.plot(t, res, lw=.7, color=ORANGE)
ax.axhline(0, color="#637280", lw=.6)
ax.set(xlabel="刺激開始からの時間 [s]", ylabel="COP変位(AP) [mm]", xlim=(0, dur))
ax.grid(alpha=.3)
fig.suptitle(f"被験者1 0.2 Hz視覚刺激(試行{trial}, {dur:g} s) COP変位から0.05 Hzトレンドと0.2 Hz付近の成分を除去", fontsize=13)
for e in ("png", "svg"):
    fig.savefig(HERE / "mura_visual_cop" / f"mura_vis0p2hz_7_removed_both.{e}", dpi=160)
print("RMS 生/トレンド除去/両方除去:", [round(float(np.std(v)), 2) for v in (x, x - trend, res)])
