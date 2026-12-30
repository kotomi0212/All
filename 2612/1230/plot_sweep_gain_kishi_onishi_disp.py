"""11/29 sweep: 視覚刺激速度 -> AP COM変位 のゲイン線図 (kishi=A, onishi=C), band2+band3をつなげて表示."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
df = pd.read_csv(ROOT / "research_sync/results/grid_ap_com_long_rest/com_displacement_sweep_response/frequency_response.csv")
names = {"A": "kishi", "C": "onishi"}
colors = {"kishi": "#176488", "onishi": "#c0572b"}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained", sharey=True)
for ax, d in zip(axes, ("up", "down")):
    for p, s in names.items():
        g = df[(df.participant == p) & (df.direction == d)].sort_values("frequency_hz")
        ax.plot(g.frequency_hz, g.gain_db_re_1_s, "o-", ms=3.5, lw=1, color=colors[s], label=s)
    ax.set_title(f"{d} sweep (band2 + band3)"); ax.set_xlabel("Frequency [Hz]"); ax.grid(alpha=.3)
axes[0].set_ylabel("Gain [dB re 1 s]\n(visual velocity → AP COM displacement)")
axes[0].legend()
out = Path(__file__).with_name("sweep_gain_kishi_onishi_disp")
fig.savefig(out.with_suffix(".png"), dpi=200); fig.savefig(out.with_suffix(".svg"))
