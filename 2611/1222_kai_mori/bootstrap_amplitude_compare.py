"""moriとsuzuki_taの0.1→0.5 Hzスイープ片振幅ブートストラップ(各10試行・10,000回)を同じ図に重ねる。"""

from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "261130"))
from analyze_1208_com import plt  # noqa: E402

SUBJECTS = {"suzuki_ta": (HERE.parent / "1221_suzuki_sweep/bootstrap_amplitude.csv", "#d44c17", -.17),
            "mori": (HERE / "bootstrap_amplitude_mori.csv", "#176a78", .17)}


def main():
    tables = {s: pd.read_csv(p) for s, (p, *_) in SUBJECTS.items()}
    freqs = sorted(tables["mori"].Hz.unique())
    top = 1.05 * max(t.hi95_mm.max() for t in tables.values())
    fig, axes = plt.subplots(2, 3, figsize=(17, 6.6), layout="constrained")
    for ax, f in zip(axes.flat, freqs):
        for s, (_, color, dx) in SUBJECTS.items():
            d = tables[s][tables[s].Hz == f]
            x = d.n + dx
            ax.vlines(x, d.lo95_mm, d.hi95_mm, color=color, linewidth=1.4)
            ax.vlines(x, d.lo90_mm, d.hi90_mm, color=color, linewidth=5, alpha=.4)
            ax.scatter(x, d.mean_mm, color=color, s=16, zorder=4)
        ax.set(title=f"{f:g} Hz   |   目標重心の片振幅", xticks=range(1, 11), xlabel="抽出試行数",
               ylabel="片振幅 [mm]", ylim=(0, top))
        ax.grid(alpha=.25)
    last = axes.flat[-1]
    last.axis("off")
    handles = [plt.Line2D([], [], color=c, marker="o", linewidth=5, alpha=.8) for _, c, _ in SUBJECTS.values()]
    last.legend(handles + [plt.Line2D([], [], color="k", linewidth=1.4), plt.Line2D([], [], color="k", linewidth=5, alpha=.4)],
                list(SUBJECTS) + ["95%区間(細線)", "90%区間(太線)"], loc="upper center", frameon=True, fontsize=11)
    for ext in ("png", "svg"):
        fig.savefig(HERE / f"bootstrap_amplitude_compare.{ext}", dpi=170)


if __name__ == "__main__":
    main()
