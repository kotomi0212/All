"""被験者1(mura) 0.2 Hz視覚刺激(試行1)のCOP(AP)生波形に、0.2 Hzちょうどの正弦波(最小二乗当てはめ)を重ねる.
x(t) ≈ c + a·cos(2π·0.2·t) + b·sin(2π·0.2·t)"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
src = (HERE / "mura_visual_cop_5figs.py").read_text(encoding="utf-8").split("sos_tr = butter")[0]
ns = {"__file__": str(HERE / "mura_visual_cop_5figs.py")}
exec(compile(src, "vis", "exec"), ns)
ORANGE, NAVY = ns["ORANGE"], ns["NAVY"]
hz, name, trial = ns["CASES"][0]
g, ap, ml, dur = ns["load"](name)
k = (g >= 0) & (g <= dur)
t, x = g[k], ap[k]
w = 2 * np.pi * float(hz)
A = np.column_stack([np.ones_like(t), np.cos(w * t), np.sin(w * t)])
c, a, b = np.linalg.lstsq(A, x, rcond=None)[0]
fit = A @ [c, a, b]
amp = np.hypot(a, b)

fig, ax = plt.subplots(figsize=(13, 4), layout="constrained")
ax.plot(t, x, lw=.7, color=ORANGE, label="COP変位(生波形)")
ax.plot(t, fit, lw=2.2, color=NAVY, label=f"0.2 Hz正弦波の当てはめ(振幅 {amp:.2f} mm)")
ax.set(xlabel="刺激開始からの時間 [s]", ylabel="COP変位(AP) [mm]", xlim=(0, dur))
ax.grid(alpha=.3); ax.legend(loc="lower right")
fig.suptitle(f"被験者1 0.2 Hz視覚刺激(試行{trial}, {dur:g} s) COP変位の生波形に0.2 Hz正弦波(最小二乗)を重ねる", fontsize=13)
for e in ("png", "svg"):
    fig.savefig(HERE / "mura_visual_cop" / f"mura_vis0p2hz_8_raw_sine0p2.{e}", dpi=160)
stim_amp_mm = 1000 * 0.2 / w
print(f"平均 {c:.2f} mm, 0.2 Hz振幅 {amp:.2f} mm, 刺激変位振幅 {stim_amp_mm:.1f} mm, 比 {amp/stim_amp_mm:.3f}, 説明率R2(平均除く) {1-np.var(x-fit)/np.var(x):.3f}")
