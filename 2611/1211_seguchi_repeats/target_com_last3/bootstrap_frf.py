"""Estimate trial-count-dependent FRF percentile intervals from the ten saved fits."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
RESAMPLES = 50_000
SEED = 20261212
QUANTILES = [.025, .05, .5, .95, .975]


def calculate(fits):
    columns = ["visual_real_m_s", "visual_imag_m_s", "target_real_m", "target_imag_m"]
    data = fits.pivot(index="trial", columns="frequency_hz", values=columns)
    if data.shape != (10, 20) or not np.isfinite(data.to_numpy()).all():
        raise ValueError("Expected complete complex fits for 10 trials and 5 frequencies")
    u = data[columns[0]].to_numpy() + 1j * data[columns[1]].to_numpy()
    y = data[columns[2]].to_numpy() + 1j * data[columns[3]].to_numpy()
    cross, power = y * u.conj(), abs(u) ** 2
    h10 = cross.sum(axis=0) / power.sum(axis=0)
    phase10 = np.angle(h10, deg=True)
    rng = np.random.default_rng(SEED)
    intervals = []
    for n in range(1, len(data) + 1):
        # One count vector represents an entire resampled set of trials across all frequencies.
        count = rng.multinomial(n, np.full(len(data), 1 / len(data)), size=RESAMPLES)
        h = (count @ cross) / (count @ power)
        quantities = (
            ("gain_s", abs(h), abs(h10)),
            ("phase_deg", phase10 + np.angle(h / h10, deg=True), phase10),
        )
        for metric, samples, reference in quantities:
            q = np.quantile(samples, QUANTILES, axis=0).T
            for f, ref, (lo95, lo90, median, hi90, hi95) in zip(data[columns[0]].columns, reference, q):
                intervals.append(dict(n=n, frequency_hz=f, metric=metric, reference_10=ref, median=median,
                                      lo95=lo95, hi95=hi95, lo90=lo90, hi90=hi90, width95=hi95-lo95))
    return pd.DataFrame(intervals)


def plot(intervals):
    plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
    frequencies = sorted(intervals.frequency_hz.unique())
    fig, axes = plt.subplots(2, len(frequencies), sharex=True, sharey="row",
                             figsize=(14.4, 6), layout="constrained")
    fig.suptitle("平均する試行数とFRFのブートストラップ区間", fontsize=16)
    for col, f in enumerate(frequencies):
        axes[0, col].set_title(f"{f:.1f} Hz")
        for ax, (metric, ylabel) in zip(axes[:, col], (("gain_s", "ゲイン [s]"),
                                                       ("phase_deg", "全10試行からの位相差 [°]"))):
            group = intervals[(intervals.frequency_hz == f) & (intervals.metric == metric)]
            ref = group.reference_10.iloc[0]
            offset = ref if metric == "phase_deg" else 0
            ax.vlines(group.n, group.lo95 - offset, group.hi95 - offset,
                      color="#8eb4cc", lw=2, label="中央95%")
            ax.vlines(group.n, group.lo90 - offset, group.hi90 - offset,
                      color="#24638b", lw=4, label="中央90%")
            ax.plot(group.n, group["median"] - offset, "o", color="#132e49", ms=3.2, label="中央値")
            ax.axhline(ref - offset, color="#aa662e", ls="--", lw=.9, label="全10試行の実測推定値")
            ax.set(xticks=[1, 2, 4, 6, 8, 10], xlim=(.55, 10.45))
            ax.grid(axis="y", color="#dbe3eb", lw=.7)
            ax.set_axisbelow(True)
            if col == 0:
                ax.set_ylabel(ylabel)
        axes[1, col].set_xlabel("平均する試行数 N")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(OUT / "bootstrap_intervals.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    intervals = calculate(pd.read_csv(OUT / "trial_frf.csv"))
    intervals.to_csv(OUT / "bootstrap_intervals.csv", index=False, encoding="utf-8-sig", float_format="%.9g")
    plot(intervals)
    print(intervals[intervals.n.isin([6, 8, 10])].round(5).to_string(index=False))
