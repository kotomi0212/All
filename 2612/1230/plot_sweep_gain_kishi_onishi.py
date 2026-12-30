"""11/29 sweep (band2/3, up/down): 視覚刺激速度 -> AP COM速度 のゲイン線図 (kishi, onishi)."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
df = pd.read_csv(ROOT / "research_sync/results/grid_ap_com_long_rest/sweep_bode_band2_3.csv", encoding="utf-8-sig")
df["subject"] = df.trial.str.split("_").str[1]
df = df[df.subject.isin(["kishi", "onishi"])]
colors = {"kishi": "#176488", "onishi": "#c0572b"}
fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained", sharey=True)
for r, band in enumerate((2, 3)):
    for c, d in enumerate(("up", "down")):
        ax = axes[r, c]
        for s in ("kishi", "onishi"):
            g = df[(df.subject == s) & (df.band == band) & (df.direction == d)].sort_values("frequency_hz")
            ax.plot(g.frequency_hz, g.gain_db, "o-", ms=3.5, lw=1, color=colors[s], label=s)
        ax.set_title(f"Band {band} · {d} sweep"); ax.grid(alpha=.3)
        if c == 0: ax.set_ylabel("Gain [dB]\n(visual velocity → AP COM velocity)")
        if r == 1: ax.set_xlabel("Frequency [Hz]")
axes[0, 0].legend()
out = Path(__file__).with_name("sweep_gain_kishi_onishi")
fig.savefig(out.with_suffix(".png"), dpi=200); fig.savefig(out.with_suffix(".svg"))
