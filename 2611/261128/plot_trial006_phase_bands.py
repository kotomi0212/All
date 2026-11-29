"""Compare frequency displays of the archived COM–stimulus phase for trial 006."""

import json

import numpy as np

from export_velocity_wavelet_phase import GRAY, OUTPUT, RECORDINGS, TICKS, add_ridge, plt


TRIAL = "band3_down_006"
VIEWS = (
    (0.18, 0.54, None),
    (0.18, 0.22, None),
    (0.18, 0.22, 0.01),
    (0.22, 0.30, None),
    (0.22, 0.30, 0.01),
    (0.22, 0.30, 0.02),
)


def frequency_bins(frequency, phase, visible, low, high, width):
    n_bins = round((high - low) / width)
    edges = np.round(np.linspace(low, high, n_bins + 1), 10)
    row_bin = np.searchsorted(edges, frequency, side="right") - 1
    row_bin[frequency == high] = n_bins - 1
    phasors = np.where(visible, np.exp(1j * np.deg2rad(phase.astype(np.float64))), 0)
    result = np.ma.masked_all((n_bins, phase.shape[1]))
    for i in range(n_bins):
        rows = row_bin == i
        resultant = phasors[rows].sum(axis=0)
        count = visible[rows].sum(axis=0)
        valid = np.abs(resultant) > 1e-12 * np.maximum(count, 1)
        result[i, valid] = np.angle(resultant[valid], deg=True)
    return edges, result


def main():
    stem = f"20261128_seguchi_100s_sweep_{TRIAL}"
    metadata = RECORDINGS / stem / f"{stem}_metadata.json"
    stimulus = json.loads(metadata.read_text(encoding="utf-8-sig"))["stimulus"]
    start, end = stimulus["analysis_interval_s"]
    first, last = stimulus["start_frequency_hz"], stimulus["end_frequency_hz"]
    if stimulus["waveform"] != "ap_velocity_log_band_sweep":
        raise ValueError("Expected a logarithmic frequency sweep")

    with np.load(OUTPUT / f"{TRIAL}_phase.npz") as archive:
        time = archive["difference_time_s"]
        frequency = archive["frequency_hz"]
        phase = archive["phase_difference_deg"]
        visible = archive["difference_visible"]
    track = first * (last / first) ** np.clip((time - start) / (end - start), 0, 1)
    dt = time[1] - time[0]
    df = frequency[1] - frequency[0]
    time_edges = np.r_[time - dt / 2, time[-1] + dt / 2]
    frequency_edges = np.r_[frequency - df / 2, frequency[-1] + df / 2]

    plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
    fig, axes = plt.subplots(3, 2, figsize=(14, 11), sharex=True, layout="constrained")
    cmap = plt.get_cmap("twilight_shifted").with_extremes(bad=GRAY)
    for ax, (low, high, width) in zip(axes.flat, VIEWS, strict=True):
        if width is None:
            rows = np.flatnonzero((frequency_edges[:-1] < high) & (frequency_edges[1:] > low))
            edges = frequency_edges[rows[0]:rows[-1] + 2]
            values = np.ma.array(phase[rows], mask=~visible[rows])
            detail = f"元のCWT周波数点（約{df:.4f} Hz間隔）"
            ticks = np.linspace(low, high, 5)
        else:
            edges, values = frequency_bins(frequency, phase, visible, low, high, width)
            detail = f"{width:.2f} Hz区画の円平均"
            ticks = edges if edges.size <= 5 else edges[::2]
            ax.hlines(edges[1:-1], 0, 100, color="#303447", alpha=0.42, linewidth=0.45, zorder=2)

        mesh = ax.pcolormesh(time_edges, edges, values, shading="flat",
                             cmap=cmap, vmin=-180, vmax=180, rasterized=True)
        add_ridge(ax, time, track)
        for edge in (start, end):
            ax.axvline(edge, color="#50576a", ls=":", lw=0.8)
        ax.set(title=f"{low:.2f}–{high:.2f} Hz ｜ {detail}", xlim=(0, 100),
               ylim=(low, high), yticks=ticks)
        ax.yaxis.set_major_formatter("{x:.2f}")

    fig.suptitle("瀬口さん 006（帯域3 Down）｜COM速度 − 刺激速度の位相差\n"
                 "白線は刺激の瞬時周波数（0.500 → 0.232 Hz）／ 灰色はパワーが小さい箇所",
                 fontsize=15)
    fig.supxlabel("刺激開始からの実時間 [s]")
    fig.supylabel("周波数 [Hz]")
    fig.colorbar(mesh, ax=axes, ticks=TICKS, shrink=0.84, label="位相差 [°]")
    fig.savefig(OUTPUT / f"{TRIAL}_phase_band_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
