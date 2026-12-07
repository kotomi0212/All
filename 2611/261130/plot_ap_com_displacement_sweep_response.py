"""Estimate the local frequency response from VR velocity to measured AP COM displacement."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, NullLocator
import pandas as pd

from plot_ap_com_sweep_response import WINDOW_CYCLES, draw_phase, estimate_response
from plot_grid_ap_com import OUTPUT, SOURCE, source_file


DESTINATION = OUTPUT / "com_displacement_sweep_response"
SUBJECTS = {"kishi": "A", "mura": "B", "onishi": "C"}
CONDITIONS = ((2, "up"), (2, "down"), (3, "up"), (3, "down"))
DISPLACEMENT = "com_ap_minus_baseline_m"


def load_responses():
    previous = pd.read_csv(OUTPUT / "sweep_bode_band2_3.csv", usecols=["trial", "band", "direction"])
    trials = previous.drop_duplicates().merge(
        pd.read_csv(OUTPUT / "summary.csv", usecols=["trial", "subject"]), on="trial", validate="one_to_one"
    )
    tables = {}
    for subject, label in SUBJECTS.items():
        for band, direction in CONDITIONS:
            matched = trials.loc[(trials.subject == subject) & (trials.band == band)
                                 & (trials.direction == direction), "trial"]
            name, = matched
            folder = SOURCE / name
            meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))
            stimulus = meta["stimulus"]
            data = pd.read_csv(OUTPUT / f"{name}.csv", usecols=["t_s", "vr_ap_m_s", DISPLACEMENT])
            response = estimate_response(data, stimulus, output_column=DISPLACEMENT).rename(columns={
                "real": "real_s", "imag": "imag_s", "gain": "gain_s", "gain_db": "gain_db_re_1_s",
                "com_velocity_amplitude_m_s": "com_displacement_amplitude_m",
                "com_velocity_chirp_partial_r2": "com_displacement_chirp_partial_r2",
            })
            tables[label, band, direction] = response.assign(
                participant=label, band=band, direction=direction,
                start_frequency_hz=stimulus["start_frequency_hz"], end_frequency_hz=stimulus["end_frequency_hz"],
            )
    return tables


def plot_participant(label, tables, gain_max):
    fig, axes = plt.subplots(3, 4, sharex="col", sharey="row", figsize=(12.6, 6.8), layout="constrained")
    fig.supxlabel("Frequency [Hz]")
    for col, (band, direction) in enumerate(CONDITIONS):
        response = tables[label, band, direction]
        start, end = response[["start_frequency_hz", "end_frequency_hz"]].iloc[0]
        low, high = sorted((start, end))
        gain, phase, coherence = axes[:, col]
        gain.set_title(f"{start:.3f} Hz → {end:.3f} Hz", fontsize=11)
        gain.plot(response.frequency_hz, response.gain_s, "o-", color="#176488", ms=3.2, lw=1)
        gain.set(ylim=(0, gain_max))
        gain.yaxis.set_major_locator(MaxNLocator(nbins=5))
        draw_phase(phase, response, marker_size=3.2)
        coherence.plot(response.frequency_hz, response.local_coherence, "o-", color="#176488", ms=3.2, lw=1)
        coherence.set(ylim=(-.04, 1.04), yticks=[0, .5, 1])
        ticks = [low, .16 if band == 2 else .35, high]
        coherence.set_xticks(ticks, labels=[f"{f:.3f}" for f in ticks])
        coherence.set_xlim(low * .975, high * 1.025)
        coherence.xaxis.set_minor_locator(NullLocator())
        for ax in axes[:, col]:
            ax.axvspan(low, response.frequency_hz.min(), color="#edf1f4", lw=0, zorder=0)
            ax.axvspan(response.frequency_hz.max(), high, color="#edf1f4", lw=0, zorder=0)
            ax.grid(color="#dce3e7", linewidth=.55)
            ax.set_axisbelow(True)
    for ax, ylabel in zip(axes[:, 0], ("Gain [s]", "Phase [deg]", "Local coherence")):
        ax.set_ylabel(ylabel)
    axes[1, -1].annotate(f"Participant {label}", (1.04, .5), xycoords="axes fraction",
                         rotation=270, va="center", ha="left", annotation_clip=False)
    stem = DESTINATION / f"participant_{label.lower()}_frequency_response"
    for extension in (".svg", ".png"):
        fig.savefig(stem.with_suffix(extension), dpi=180)
    plt.close(fig)


def main():
    tables = load_responses()
    combined = pd.concat(tables.values(), ignore_index=True)
    identifiers = ["participant", "band", "direction", "start_frequency_hz", "end_frequency_hz"]
    DESTINATION.mkdir(exist_ok=True)
    combined[identifiers + combined.columns.drop(identifiers).tolist()].to_csv(
        DESTINATION / "frequency_response.csv", index=False, float_format="%.10g"
    )
    # Share the gain scale across all trials and preserve every estimate.
    gain_max = 1.06 * combined.gain_s.max()
    for label in SUBJECTS.values():
        plot_participant(label, tables, gain_max)
    print(f"{len(tables)} trials, {len(combined)} estimates using {WINDOW_CYCLES}-cycle windows")
    print(DESTINATION)


if __name__ == "__main__":
    main()
