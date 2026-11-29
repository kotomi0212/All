"""Plot logged stimulus and estimated COM velocity CWT power for the three matched trials."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator
import numpy as np
import pandas as pd
import pywt
from scipy.signal import butter, sosfiltfilt


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "research_sync" / "recordings" / "saved"
OUTPUT = HERE / "wavelet_multicosine"
SUBJECTS = ("takato", "seguchi", "otsubo")
RATE_HZ = 90
DT = 1 / RATE_HZ
WAVELET = "cmor1.5-1.0"
FREQUENCIES = np.geomspace(0.02, 1.6, 400)
SCALES = pywt.frequency2scale(WAVELET, FREQUENCIES * DT)
TICKS = [0.02, 0.05, 0.1, 0.2, 0.45, 0.9, 1.5]


def power(signal):
    # Resolve the sampled Morlet kernel even at the largest scale (0.02 Hz).
    coefficients, frequencies = pywt.cwt(
        signal - signal.mean(), SCALES, WAVELET, sampling_period=DT, method="fft", precision=17
    )
    np.testing.assert_allclose(frequencies, FREQUENCIES)
    result = np.abs(coefficients) ** 2
    if not np.isfinite(result).all() or result.max() <= 0:
        raise ValueError("Invalid CWT power")
    return result


def trial(subject):
    name = f"20261124_{subject}_100s_multicosine10_equal_velocity_001"
    folder = SOURCE / name
    meta = json.loads((folder / f"{name}_metadata.json").read_text(encoding="utf-8-sig"))
    quest = pd.read_csv(folder / f"{name}_quest.csv")
    balance = pd.read_csv(folder / f"{name}_combalance.csv")
    if meta["termination"] != "complete":
        raise ValueError(f"Incomplete trial: {name}")

    # AP sign, contact origin correction, and clock alignment follow trial_signals.py.
    mass = meta["weight_estimate"]["body_mass_kg"]
    height = meta["participant"]["height_cm"] / 100
    mb, lb, jb = 0.978 * mass, 0.513 * height, 0.0473 * mass * height**2
    coefficient = jb / (mb * lb) + 0.039 * height + lb
    origin_below = -float(meta["device_parameters"]["FpAz0"])
    com_mm = 1000 * (
        balance.sensor_Mx_Nm - (origin_below + coefficient) * balance.sensor_Fy_N
    ) / (mb * 9.80665)

    quest_time = quest.stimulus_elapsed_s.to_numpy()
    com_time = np.interp(
        balance.pc_estimated_sample_time_s,
        quest.pc_mapped_time_s,
        quest_time,
        left=np.nan,
        right=np.nan,
    )
    observed = np.isfinite(com_time)
    com_time = com_time[observed]
    for timestamps in (quest_time, com_time):
        steps = np.diff(timestamps)
        if not (np.all(steps > 0) and steps.max() < 0.1):
            raise ValueError(f"Timestamp order or continuity failed: {name}")

    full_time = np.arange(com_time[0], com_time[-1], DT)
    raw_com = np.interp(full_time, com_time, com_mm[observed])
    sos = butter(4, 0.02, btype="highpass", fs=RATE_HZ, output="sos")
    filtered_com = sosfiltfilt(sos, raw_com, padlen=min(50 * RATE_HZ, len(raw_com) - 1))
    com_velocity = np.gradient(filtered_com, DT, edge_order=2)

    stimulus = meta["stimulus"]
    t = np.arange(round(stimulus["duration_s"] * RATE_HZ)) * DT
    t = t[(t >= max(quest_time[0], full_time[0])) & (t <= min(quest_time[-1], full_time[-1]))]
    input_velocity = np.interp(t, quest_time, 1000 * quest.ap_velocity_m_s)
    output_velocity = np.interp(t, full_time, com_velocity)
    core_start, core_end = stimulus["analysis_interval_s"]
    if t[0] > core_start or t[-1] < core_end:
        raise ValueError(f"Common samples do not cover the core interval: {name}")
    return t, (power(input_velocity), power(output_velocity)), stimulus


def draw(rows, norms, filename):
    fig, axes = plt.subplots(
        len(rows), 2, figsize=(13, 2.85 * len(rows) + 1.15),
        squeeze=False, sharex=True, sharey=True, layout="constrained",
    )
    fig.suptitle("Wavelet power | 24 Nov 2026 | 100 s equal-velocity multicosine", fontsize=15)
    titles = ("Stimulus velocity", "COM velocity | 0.02 Hz high-pass")
    for row, (subject, (time, powers, stimulus)) in enumerate(rows):
        for col, (ax, values, norm, title) in enumerate(zip(axes[row], powers, norms, titles)):
            mesh = ax.pcolormesh(
                time[::3], FREQUENCIES, values[:, ::3], shading="auto", cmap="magma", norm=norm
            )
            ax.set_facecolor("#fafafa")
            for edge in stimulus["analysis_interval_s"]:
                ax.axvline(edge, color="white", ls=":", lw=0.9, alpha=0.8)
            ax.set(yscale="log", ylim=(0.02, 1.6), xlim=(0, 100))
            ax.yaxis.set_major_locator(FixedLocator(TICKS))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xticks(np.arange(0, 101, 10))
            if row == 0:
                ax.set_title(title)
            if col == 0:
                ax.set_ylabel(f"{subject.title()}  |  Frequency [Hz]")
            if row == len(rows) - 1:
                ax.set_xlabel("Time from stimulus onset [s]")
        if row == 0:
            first_row_meshes = [ax.collections[0] for ax in axes[row]]
    for col, mesh in enumerate(first_row_meshes):
        scale = ("linear", "log")[col]
        fig.colorbar(mesh, ax=axes[:, col].tolist(), shrink=0.9, label=f"|W|²  [(mm/s)²]  ({scale})")
    fig.savefig(OUTPUT / filename, dpi=150)
    plt.close(fig)


def main():
    plt.rcParams.update({"font.size": 10})
    trials = {subject: trial(subject) for subject in SUBJECTS}
    stimulus_frequencies = [data[2]["frequencies_hz"] for data in trials.values()]
    if any(freq != stimulus_frequencies[0] for freq in stimulus_frequencies):
        raise ValueError("Trials do not share the same stimulus frequencies")
    maxima = [max(data[1][col].max() for data in trials.values()) for col in range(2)]
    norms = (
        Normalize(vmin=0, vmax=maxima[0]),
        LogNorm(vmin=maxima[1] * 1e-4, vmax=maxima[1], clip=True),
    )
    OUTPUT.mkdir(exist_ok=True)
    draw(list(trials.items()), norms, "all_three_wavelet_power.png")
    for subject, data in trials.items():
        draw([(subject, data)], norms, f"{subject}_wavelet_power.png")
        print(subject, "samples", data[0].size, "range", data[0][[0, -1]], "maxima", [p.max() for p in data[1]])


if __name__ == "__main__":
    main()

