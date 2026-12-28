"""otsubo 12/20 単一周波数(0.2 Hz, 15周期)全5試行のCOM(AP)の生波形(フィルタなし、刺激前-3〜-1 sでゼロ点のみ)。"""
import re
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sweep_raw_cop_com import raw_signals  # noqa: E402
from sweep_cop_raw import SOURCE, HERE  # noqa: E402

FREQ = "0.2"
folders = sorted(p for p in SOURCE.iterdir()
                 if re.match(rf"20261220_otsubo_pilot_ap_single_sine_20cm_s_{FREQ}hz_15cycles_\d+$", p.name))
fig, axes = plt.subplots(len(folders), 1, figsize=(13, 2.4 * len(folders) + 1), sharex=True, sharey=True, layout="constrained")
for ax, p in zip(np.atleast_1d(axes), folders):
    t, _, com, stim = raw_signals(p)
    com = com - com[(t >= -3) & (t < -1)].mean()
    k = (t >= -3) & (t <= stim["duration_s"])
    ax.plot(t[k], com[k], lw=.6, color="#7b5ea7")
    ax.axhline(0, color="#637280", lw=.6)
    ax.set_ylabel(f"試行{int(p.name.split('_')[-1])}\nCOM(AP) [mm]", fontsize=9)
    ax.grid(alpha=.3)
    print(p.name, "duration", round(stim["duration_s"], 1), "s", {k: stim[k] for k in ("frequency_hz", "cycles") if k in stim})
np.atleast_1d(axes)[-1].set(xlabel="刺激開始からの時間 [s]", xlim=(-3, stim["duration_s"]))
fig.suptitle(f"otsubo 12/20 単一周波数 {FREQ} Hz(15周期) COM(AP)の生波形(フィルタなし・刺激前でゼロ点)", fontsize=12)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"single_sine_{FREQ}hz_raw.{ext}", dpi=140)
