"""被験者1(mura) 0.2 Hz視覚刺激(試行1)のCOP(AP)生波形に、0.2 Hz付近(0.15〜0.25 Hz)の成分を重ねる。
バンドパスは2次Butterworth・ゼロ位相。成分は平均0なので、見比べやすいよう生波形の平均を足して表示する。"""
import runpy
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
RATE, ORANGE, NAVY = ns["RATE"], ns["ORANGE"], ns["NAVY"]
hz, name, trial = ns["CASES"][0]
g, ap, ml, dur = ns["load"](name)
k = (g >= 0) & (g <= dur)
t, x = g[k], ap[k]
band = sosfiltfilt(butter(2, [0.15, 0.25], btype="band", fs=RATE, output="sos"), x - x.mean(), padlen=len(x) - 1)

fig, ax = plt.subplots(figsize=(13, 4), layout="constrained")
ax.plot(t, x, lw=.7, color=ORANGE, label="COP変位(生波形)")
ax.plot(t, band + x.mean(), lw=2.2, color=NAVY, label="0.2 Hz付近(0.15〜0.25 Hz)の成分 + 平均")
ax.set(xlabel="刺激開始からの時間 [s]", ylabel="COP変位(AP) [mm]", xlim=(0, dur))
ax.grid(alpha=.3); ax.legend(loc="lower right")
fig.suptitle(f"被験者1 0.2 Hz視覚刺激(試行{trial}, {dur:g} s) COP変位の生波形に0.2 Hz付近の成分を重ねる", fontsize=13)
for e in ("png", "svg"):
    fig.savefig(HERE / "mura_visual_cop" / f"mura_vis0p2hz_6_raw_band0p2.{e}", dpi=160)
print("band振幅(片側) 約", round((band.max() - band.min()) / 2, 2), "mm")
