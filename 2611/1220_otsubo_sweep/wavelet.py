"""Complex-Morlet CWT of Otsubo's 0.2->0.4 Hz up-sweep target COM (016-020, mean), in the style of 1212_target/wavelet_step.py."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib.patheffects as pe
import numpy as np
from scipy.signal import fftconvolve, resample_poly

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from overlay import SUBJECT, TRIALS, load_trial, plt, RATE, SOURCE, source_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()

    meta_path = source_file(args.source / f"20261220_{SUBJECT}_pilot_ap_0.2_0.4hz_sweep_20cm_s_5cycles_up_016",
                            "metadata.json")
    stimulus = json.loads(meta_path.read_text(encoding="utf-8-sig"))["stimulus"]
    duration = stimulus["duration_s"]
    blocks = stimulus["frequency_blocks"]
    time100 = np.arange(round(duration * RATE) + 1) / RATE
    loaded = [load_trial(args.source, trial, time100) for trial in TRIALS]
    signals = np.array([[v, t] for v, t, *_ in loaded]) * 1000  # mm/s, mm
    if not np.isfinite(signals).all():
        raise ValueError("Nonfinite waveform")
    data_100 = signals.mean(axis=0)  # (velocity, target), mean of the five trials

    # Complex Morlet CWT with L1 scaling (local sinusoidal amplitude), as in 1212_target/wavelet.py.
    fs = 10
    data = resample_poly(data_100 - data_100.mean(axis=1)[:, None], 1, 10, axis=1, padtype="line")
    time = time100[::10]
    freq = np.arange(0.05, .801, .002)
    amplitude = np.empty((2, len(freq), data.shape[1]))
    for j, f in enumerate(freq):
        sigma = 6 / (2 * np.pi * f)
        n = int(np.ceil(5 * sigma * fs))
        tau = np.arange(-n, n + 1) / fs
        env = np.exp(-.5 * (tau / sigma) ** 2)
        kernel = 2 * env * (np.exp(2j * np.pi * f * tau) - np.exp(-18)) / env.sum()
        amplitude[:, j] = abs(fftconvolve(data, kernel[None, :], mode="same", axes=1))
    visual_ridge = freq[amplitude[0].argmax(axis=0)]
    for b in blocks:
        a, e = b["analysis_interval_s"]
        print(b["frequency_hz"], "Hz: median visual-velocity ridge",
              np.median(visual_ridge[(time >= a) & (time < e)]))

    # Set frequency incl. the half-cosine transition.
    (f1, f2), (t0, t1) = [b["frequency_hz"] for b in blocks], stimulus["transition_intervals_s"][0]
    set_time = np.linspace(0, duration, 2000)
    set_freq = np.where(set_time < t0, f1, np.where(set_time > t1, f2,
                        f1 + (f2 - f1) * (1 - np.cos(np.pi * (set_time - t0) / (t1 - t0))) / 2))

    fig, ax = plt.subplots(figsize=(15, 5.6))
    fig.subplots_adjust(left=.065, right=.89, bottom=.16, top=.82)
    im = ax.pcolormesh(time, freq, amplitude[1], shading="auto", cmap="inferno", vmin=0)
    cb = fig.colorbar(im, cax=fig.add_axes([.907, .16, .015, .66]))
    cb.set_label("目標重心変位の局所振幅 [mm]", fontsize=11)
    for b in blocks:
        a, e = b["analysis_interval_s"]
        ax.axvline(a, color="white", alpha=.35, lw=.8, ls="--")
        ax.text((a + e) / 2, 1.025, f"{b['frequency_hz']} Hz", transform=ax.get_xaxis_transform(),
                ha="center", fontsize=11)
    ax.axvline(e, color="white", alpha=.35, lw=.8, ls="--")
    ax.plot(set_time, set_freq, color="white", lw=2.1,
            path_effects=[pe.Stroke(linewidth=3.5, foreground="#18152b99"), pe.Normal()])
    ax.set(xlim=(0, duration), ylim=(.05, .8), xticks=np.arange(0, 41, 5), yticks=np.arange(.1, .81, .1),
           xlabel="刺激開始からの時間 [s]", ylabel="周波数 [Hz]")
    fig.suptitle("目標重心変位の連続ウェーブレット変換　｜　白線：視覚刺激の設定周波数", fontsize=16, y=.974)
    fig.text(.065, .035, "otsubo 016–020　5試行平均　／　複素Morlet　　白線は遷移区間（半コサイン）を含む設定周波数。"
             "破線は刺激区間の境界。両端付近は窓の影響を受けます。", color="#435365")
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / "wavelet_step.png", dpi=200)
    np.savez_compressed(args.output / "wavelet.npz", time_s=time, frequency_hz=freq,
                        visual_mm_s=amplitude[0], target_mm=amplitude[1], visual_ridge_hz=visual_ridge)


if __name__ == "__main__":
    main()
