import matplotlib; matplotlib.rcParams["svg.fonttype"] = "none"
"""実験2の刺激(kishiで実施した46周波数重ね合わせ刺激)の速度波形。設計波形(research_sync.study_stimuli, low_band.evaluate)。
0.05-0.50 Hz を 0.01 Hz 刻み46成分, 成分速度 一定, ランダム位相(seed 0), 100 s, 両端5 sの5次ランプ。変位 p-p 0.30 m(ランプ込み全体)。
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; ALL = HERE.parents[1]
sys.path.insert(0, str(ALL)); from research_sync.study_stimuli import profile, BANDLIMITED_30CM
from research_sync.low_band import evaluate
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
c = profile(BANDLIMITED_30CM); T = np.arange(0, 100 + 1e-9, .01); x, v, a = evaluate(T, c)[:3]
pd.DataFrame(dict(t_s=T, disp_m=x, vel_m_s=v, acc_m_s2=a)).to_csv(HERE / "exp2_stimulus_design.csv", index=False)
print("設計 速度 p-p %.3f m/s, max %.3f, min %.3f; 成分速度 %.2f mm/s ×46; 変位 p-p %.3f m" % (np.ptp(v), v.max(), v.min(), c["velocity_component_m_s"] * 1000, np.ptp(x)))
fig, ax = plt.subplots(figsize=(12, 3.8))
ax.plot(T, v * 1000, c="k", lw=.8); ax.axhline(0, c="gray", lw=.5)
ax.set_ylabel("刺激速度 [mm/s]"); ax.set_xlabel("時刻 [s]"); ax.set_xlim(0, 100); ax.grid(alpha=.3)
ax.set_title(f"実験2 刺激(46周波数重ね合わせ, 0.05–0.50 Hz・0.01 Hz刻み・成分速度一定 {c['velocity_component_m_s']*1000:.1f} mm/s, 100 s)  速度 p-p {np.ptp(v)*1000:.0f} mm/s, 変位 p-p {np.ptp(x)*100:.0f} cm", fontsize=10)
plt.tight_layout(); plt.savefig(HERE / "exp2_stimulus_velocity.png", dpi=140); plt.savefig(HERE / "exp2_stimulus_velocity.svg", format="svg")
