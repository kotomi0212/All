"""Overlay visual stimulus velocity and AP COM for a recorded logarithmic sweep."""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_grid_ap_com import OUTPUT, SOURCE, source_file


PANELS = (
    ("com_ap_minus_baseline_m", "COM displacement from baseline [mm]", "#a05223"),
    ("com_ap_velocity_m_s", "COM velocity [mm/s]", "#1f745a"),
)
STIMULUS_COLOR = "#176488"


def phase_fit(time, signal, onset, initial, final, duration):
    rate = np.log(final / initial) / duration
    phase = 2 * np.pi * initial * np.expm1(rate * (time - onset)) / rate
    trend = np.column_stack([np.ones(len(time)), time - time.mean()])
    model = np.column_stack([trend, np.sin(phase), np.cos(phase)])
    trend_residual = np.linalg.lstsq(trend, signal, rcond=None)[1][0]
    full_residual = np.linalg.lstsq(model, signal, rcond=None)[1][0]
    return 1 - full_residual / trend_residual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial")
    parser.add_argument("--full-only", action="store_true", help="Export a wide figure without the detail panels")
    args = parser.parse_args()
    folder = SOURCE / args.trial
    meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))
    stimulus = meta["stimulus"]
    if stimulus["waveform"] != "ap_velocity_log_band_sweep":
        parser.error("trial must use the logarithmic visual velocity sweep")
    onset = stimulus["onset_s"]
    duration = stimulus["sweep_s"]
    initial = stimulus["start_frequency_hz"]
    final = stimulus["end_frequency_hz"]
    data = pd.read_csv(OUTPUT / f"{args.trial}.csv")
    window = (onset + duration - 25, onset + duration)
    for limits in ((onset, onset + 25), (onset + 30, onset + 55), window):
        points = data.loc[data.t_s.between(*limits)]
        scores = [phase_fit(points.t_s.to_numpy(), points[column].to_numpy(), onset, initial, final, duration)
                  for column in ("vr_ap_m_s", *(panel[0] for panel in PANELS))]
        print(f"{limits[0]:g}-{limits[1]:g} s: stimulus={scores[0]:.6f}, "
              f"COM displacement={scores[1]:.4f}, COM velocity={scores[2]:.4f}")

    with plt.rc_context({"font.family": "Times New Roman", "font.size": 10,
                         "xtick.direction": "in", "ytick.direction": "in"}):
        full = (-4.25, data.t_s.iloc[-1])
        limits_by_column = (full,) if args.full_only else (full, window)
        fig, axes = plt.subplots(
            2, len(limits_by_column), squeeze=False, sharex="col", layout="constrained",
            figsize=(10.6, 3.8) if args.full_only else (10.5, 4.9),
            width_ratios=None if args.full_only else [1.25, 1],
        )
        for row, (column, label, color) in enumerate(PANELS):
            response = data[column] * 1000
            shown = response[data.t_s >= -4.25]
            margin = (shown.max() - shown.min()) * .06
            for col, limits in enumerate(limits_by_column):
                ax = axes[row, col]
                right = ax.twinx()
                ax.plot(data.t_s, data.vr_ap_m_s * 1000, color=STIMULUS_COLOR, lw=1)
                right.plot(data.t_s, response, color=color, alpha=.80, lw=.85)
                ax.set(xlim=limits, ylim=(-115, 115))
                right.set_ylim(shown.min() - margin, shown.max() + margin)
                ax.set_ylabel("Visual stimulus velocity [mm/s]", color=STIMULUS_COLOR)
                right.set_ylabel(label, color=color)
                ax.tick_params(axis="y", colors=STIMULUS_COLOR)
                right.tick_params(axis="y", colors=color)
                ax.grid(color="#d7dadd", linewidth=.45)
                if col == 0 and not args.full_only:
                    ax.axvspan(*window, color="#edf1f4", lw=0, zorder=0)
                if row == 0 and not args.full_only:
                    ax.set_title("Full trial" if col == 0 else f"Detail ({window[0]:g}–{window[1]:g} s)")
                if row == 1:
                    ax.set_xlabel("Time from stimulus onset [s]")
        suffix = "_full" if args.full_only else ""
        stem = OUTPUT / f"{args.trial}_velocity_com_overlay{suffix}"
        for suffix in (".png", ".svg"):
            fig.savefig(stem.with_suffix(suffix), dpi=250, bbox_inches="tight", pad_inches=.05)
        plt.close(fig)


if __name__ == "__main__":
    main()
