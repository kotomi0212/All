"""Trial-count bootstrap of the suzuki_ta up-sweep FRF (same scheme as 1211_seguchi_repeats/bootstrap_10.py).

For n = 1..10, draw n of the 10 trials with replacement (10,000 times), average their waveforms,
and compute the per-block H1 = sum(Y U*) / sum(|U|^2) over all whole cycles of the block (target COM / stimulus velocity).
"""

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1220_otsubo_sweep"))
sys.path.insert(0, str(HERE.parent / "261130"))
from analyze import CONDITION, DATE, SUBJECT, TRIALS
from overlay import RATE, SOURCE, load_trial, plt, source_file
from phase_windows import cycle_coefficients

DRAWS = 10000
SEED = 1221
COLORS = dict(ci95="#165677", ci90="#55afbe", mean="#102e48", median="#d44c17")


def circular_summary(phase_deg):
    """Circular mean and median-like centre, and 5/95 and 2.5/97.5 deviations, along the last axis of (draws,)."""
    centre = np.degrees(np.angle(np.exp(1j * np.radians(phase_deg)).mean()))
    dev = (phase_deg - centre + 180) % 360 - 180
    return centre, centre + np.percentile(dev, [50, 5, 95, 2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--draws", type=int, default=DRAWS)
    args = parser.parse_args()

    folder = args.source / f"{DATE}_{SUBJECT}_{CONDITION.removeprefix('study_')}_001"
    stimulus = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]
    blocks = stimulus["frequency_blocks"]
    time = np.arange(round(stimulus["duration_s"] * RATE) + 1) / RATE
    loaded = [load_trial(args.source, t, time, SUBJECT, DATE, CONDITION) for t in TRIALS]
    velocity = np.array([v for v, *_ in loaded])
    target = np.array([t for _, t, *_ in loaded])
    if not np.isfinite(velocity).all() or not np.isfinite(target).all():
        raise ValueError("Nonfinite waveform")
    total = len(TRIALS)

    rng = np.random.default_rng(SEED)
    rows, combos = [], []
    for block in blocks:
        f = block["frequency_hz"]
        coeff = np.array([cycle_coefficients(time, v, t, block) for v, t in zip(velocity, target)])  # (trials, cycles, 2)
        yu = (coeff[..., 1] * coeff[..., 0].conj()).sum(1)
        uu = (abs(coeff[..., 0]) ** 2).sum(1)
        full = (yu.sum() / uu.sum())
        ref = np.degrees(np.angle(full))
        for n in range(1, total + 1):
            for idx in combinations(range(total), n):  # every subset without replacement
                h = yu[list(idx)].sum() / uu[list(idx)].sum()
                phase = ref + (np.degrees(np.angle(h)) - ref + 180) % 360 - 180
                combos.append([f, n, 1000 * abs(h), phase])
            weights = rng.multinomial(n, np.ones(total) / total, args.draws) / n  # resample n trials with replacement
            h = (weights @ yu) / (weights @ uu)
            gain = 1000 * abs(h)  # [ms] = mm per (m/s)
            g = [gain.mean(), *np.percentile(gain, [50, 5, 95, 2.5, 97.5])]
            c, p = circular_summary(np.degrees(np.angle(h)))
            rows.append([f, n, *g, c, *p])
    names = ["mean", "median", "lo90", "hi90", "lo95", "hi95"]
    table = pd.DataFrame(rows, columns=["Hz", "n"] + [f"gain_{k}_ms" for k in names]
                         + ["phase_mean_deg"] + [f"phase_{k}_deg" for k in ("median", "lo90", "hi90", "lo95", "hi95")])
    combo_table = pd.DataFrame(combos, columns=["Hz", "n", "gain_ms", "phase_deg"])
    combo_table.to_csv(args.output / "subset_combinations.csv", index=False, float_format="%.9g", encoding="utf-8-sig")
    assert np.isfinite(table.drop(columns="Hz").to_numpy()).all()
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / "bootstrap_trials.csv", index=False, float_format="%.9g", encoding="utf-8-sig")

    for quantity, label, unit, with_combos in [(q, l, u, c) for c in (False, True) for q, l, u in (("gain", "ゲイン（目標重心変位／刺激速度）", "ms"), ("phase", "位相", "°"))]:
        fig, axes = plt.subplots(3, 2, figsize=(11, 10), layout="constrained")
        for ax, block in zip(axes.flat, blocks):
            d = table[table.Hz == block["frequency_hz"]]
            if quantity == "gain":
                c, m, l90, h90, l95, h95 = (d[f"gain_{k}_ms"] for k in ("mean", "median", "lo90", "hi90", "lo95", "hi95"))
            else:
                c, m, l90, h90, l95, h95 = (d[f"phase_{k}_deg"] for k in ("mean", "median", "lo90", "hi90", "lo95", "hi95"))
            if with_combos:
                k = combo_table[combo_table.Hz == block["frequency_hz"]]
                ax.scatter(k.n + .22, k[f"{quantity}_ms" if quantity == "gain" else "phase_deg"], s=9, color="#ad521f",
                           alpha=.5, zorder=6, linewidths=0, label="重複なし全組み合わせ")
            ax.vlines(d.n, l95, h95, color=COLORS["ci95"], label="95%区間")
            ax.vlines(d.n, l90, h90, color=COLORS["ci90"], linewidth=6, label="90%区間")
            ax.scatter(d.n, c, color=COLORS["mean"], s=20, zorder=4, label="平均")
            ax.scatter(d.n, m, marker="_", color=COLORS["median"], s=120, zorder=5, label="中央値")
            ax.set(title=f"{block['frequency_hz']:g} Hz", xticks=range(1, total + 1), xlabel="抽出試行数", ylabel=f"{label} [{unit}]")
            if quantity == "gain":
                ax.set_ylim(0, None)
            else:
                ax.axhline(0, color="#bbbbbb", linewidth=.7)
            ax.grid(axis="y", alpha=.2)
            ax.spines[["top", "right"]].set_visible(False)
        axes.flat[-1].axis("off")
        axes.flat[0].legend(ncol=3 if with_combos else 2, fontsize=8, frameon=False)
        fig.suptitle(f"suzuki_ta 上昇スイープ  {label}   /   10試行から各{args.draws:,}回復元抽出{'＋重複なし全組み合わせ' if with_combos else ''}（各ブロック全5周期）", fontsize=12)
        for ext in ("png", "svg"):
            fig.savefig(args.output / f"bootstrap_trials_{quantity}{'_with_combinations' if with_combos else ''}.{ext}", dpi=170)
        plt.close(fig)
    print(table[table.n.isin([1, 3, 5, 10])].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
