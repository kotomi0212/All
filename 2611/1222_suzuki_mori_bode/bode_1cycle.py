"""suzuki_ta(12/21)・mori(12/22)の本実験(0.1->0.5 Hz上昇スイープ)の前から8試行で、各周波数ブロックの1周期窓FRFを求め、ボード線図(箱ひげ)にする。

各周波数ブロックの各周期(5周期)ごとに、8試行をまとめて H1 = sum(Y U*)/sum(|U|^2) を作る(Y=目標COM, U=刺激速度)。
ゲイン=|H1|、位相=arg H1、コヒーレンス=|sum(Y U*)|^2 / (sum|U|^2 * sum|Y|^2) (1周期窓では窓内コヒーレンスが常に1なので、8試行間の整合性として定義)。
1周波数あたり5点(周期1〜5)→5点の平均(位相は円平均)を線で結び、ひげは5点の最小〜最大。ひげは周期間のばらつきの記述であり信頼区間ではない。
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1220_otsubo_sweep"))
sys.path.insert(0, str(HERE.parent / "261130"))
from overlay import RATE, SOURCE, load_trial, plt, source_file
from phase_windows import cycle_coefficients

CONDITION = "study_pilot_ap_0.1_0.5hz_sweep_20cm_s_5cycles_up"
SUBJECTS = {"suzuki_ta": "20261221", "mori": "20261222"}
TRIALS = range(1, 9)
COLORS = {"suzuki_ta": "#176a78", "mori": "#d44c17"}


def estimate(source):
    rows = []
    for subject, date in SUBJECTS.items():
        folder = source / f"{date}_{subject}_{CONDITION.removeprefix('study_')}_001"
        stimulus = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]
        time = np.arange(round(stimulus["duration_s"] * RATE) + 1) / RATE
        loaded = [load_trial(source, t, time, subject, date, CONDITION) for t in TRIALS]
        velocity = np.array([v for v, *_ in loaded]); target = np.array([t for _, t, *_ in loaded])
        if not np.isfinite(velocity).all() or not np.isfinite(target).all():
            raise ValueError("Nonfinite waveform")
        for block in stimulus["frequency_blocks"]:
            coeff = np.array([cycle_coefficients(time, v, t, block) for v, t in zip(velocity, target)])  # (trials, cycles, 2)
            u, y = coeff[..., 0], coeff[..., 1]
            for c in range(u.shape[1]):
                yu = (y[:, c] * u[:, c].conj()).sum(); uu = (abs(u[:, c]) ** 2).sum(); yy = (abs(y[:, c]) ** 2).sum()
                h = yu / uu
                rows.append(dict(subject=subject, frequency_hz=block["frequency_hz"], cycle=c + 1,
                                 gain_ms=1000 * abs(h), phase_deg=np.degrees(np.angle(h)),
                                 coherence=abs(yu) ** 2 / (uu * yy)))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=SOURCE)
    args = p.parse_args()
    data = estimate(args.source)
    data.to_csv(HERE / "frf_1cycle_8trials.csv", index=False, float_format="%.9g", encoding="utf-8-sig")
    freqs = sorted(data.frequency_hz.unique())
    metrics = [("gain_ms", "ゲイン（目標重心変位／刺激速度）[ms]"), ("phase_deg", "位相 [°]"), ("coherence", "コヒーレンス（8試行間）")]
    for subjects, name in [(list(SUBJECTS), "both"), *[([s], s) for s in SUBJECTS]]:
        fig, axes = plt.subplots(3, 1, figsize=(7, 9), sharex=True, layout="constrained")
        for ax, (col, label) in zip(axes, metrics):
            for k, s in enumerate(subjects):
                off = (k - (len(subjects) - 1) / 2) * 0.012 * 1 if len(subjects) > 1 else 0
                pos = [f * (1 + 1.6 * off) for f in freqs]
                vals = [data[(data.subject == s) & (data.frequency_hz == f)][col].to_numpy() for f in freqs]
                col_ = COLORS[s]
                mean = []
                for v in vals:
                    mean.append(np.degrees(np.angle(np.exp(1j * np.radians(v)).mean())) if col == "phase_deg" else v.mean())
                wrap = [m + (v - m + 180) % 360 - 180 if col == "phase_deg" else v for m, v in zip(mean, vals)]
                lo = [m - w.min() for m, w in zip(mean, wrap)]
                hi = [w.max() - m for m, w in zip(mean, wrap)]
                ax.errorbar(pos, mean, yerr=[lo, hi], fmt="o-", color=col_, capsize=4, linewidth=1.4, markersize=5, label=s)
            ax.set_xscale("log"); ax.set_ylabel(label)
            ax.grid(color="#dce3eb", linewidth=.65, which="both"); ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if col == "phase_deg":
                ax.axhline(0, color="#8491a0", linewidth=.8); ax.set_ylim(-190, 190); ax.set_yticks([-180, -90, 0, 90, 180])
            elif col == "coherence":
                ax.set_ylim(0, 1.05)
            else:
                ax.set_ylim(0, None)
        axes[-1].set_xticks(freqs, [f"{f:g}" for f in freqs]); axes[-1].minorticks_off(); axes[-1].set_xlabel("周波数 [Hz]")
        axes[-1].set_xlim(min(freqs) * .85, max(freqs) * 1.18)
        if len(subjects) > 1:
            axes[0].legend(frameon=False)
        for ext in ("png", "svg"):
            fig.savefig(HERE / f"bode_mean_whisker_{name}.{ext}", dpi=160)
        plt.close(fig)
    print(data.groupby(["subject", "frequency_hz"])[["gain_ms", "phase_deg", "coherence"]].agg(["median", "min", "max"]).round(2).to_string())


if __name__ == "__main__":
    main()
