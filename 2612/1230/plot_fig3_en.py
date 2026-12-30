"""11/29 sweep: band2とband3を周波数軸でつなげたゲイン線図 (kishi, onishi)."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams['font.family']='Times New Roman'; plt.rcParams['font.size']=11

ROOT = Path(__file__).resolve().parents[2]
df = pd.read_csv(ROOT / "research_sync/results/grid_ap_com_long_rest/sweep_bode_band2_3.csv", encoding="utf-8-sig")
df["subject"] = df.trial.str.split("_").str[1]
df = df[df.subject.isin(["kishi", "onishi"])]
colors = {"kishi": "#176488", "onishi": "#c0572b"}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained", sharey=True)
for ax, d in zip(axes, ("up", "down")):
    for s in colors:
        g = df[(df.subject == s) & (df.direction == d)].sort_values("frequency_hz")
        ax.plot(g.frequency_hz, g.gain_db, "o-", ms=3.5, lw=1, color=colors[s], label={"kishi":"Subject 3","onishi":"Subject 4"}[s])
    ax.set_title(f"{d} sweep"); ax.set_xlabel("Frequency [Hz]"); ax.grid(alpha=.3)
axes[0].set_ylabel("Gain [dB]\n(visual vel. → AP COM vel.)")
axes[0].legend(fontsize=8)
out = Path(__file__).with_name("fig3_sweep_gain_en")
fig.savefig(out.with_suffix(".png"), dpi=220); fig.savefig(out.with_suffix(".svg"))
