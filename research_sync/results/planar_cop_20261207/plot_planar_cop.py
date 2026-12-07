from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

RECORDINGS = Path(sys.argv[1]).resolve()
OUTPUT = Path(__file__).resolve().parent
SUBJECTS = dict(seguchi="瀬口", iwamoto="岩本", takato="たかと",
                sakamoto="坂本", kamiya="神谷", tao="田尾")
SPEEDS = (5, 10, 50, 100, 500)
DURATION = 94
NORM = Normalize(0, DURATION)
CMAP = "viridis"
FORCE_COLUMNS = ["pc_estimated_sample_time_s", "sensor_Fx_N", "sensor_Fy_N",
                 "sensor_Fz_N", "sensor_Mx_Nm", "sensor_My_Nm"]

plt.rcParams.update({"font.family": "Meiryo", "font.size": 10,
                     "axes.edgecolor": "#a5adb6", "axes.labelcolor": "#273441",
                     "text.color": "#273441", "xtick.color": "#465766",
                     "ytick.color": "#465766"})


@dataclass
class Trial:
    subject: str
    speed: int
    number: int
    time: np.ndarray
    xy: np.ndarray
    segments: np.ndarray
    segment_time: np.ndarray
    folder: Path
    termination: str


def read_trial(folder, prefix, subject, speed, termination):
    def source(suffix):
        return folder / f"{prefix}{suffix}"

    meta = json.loads(source("metadata.json").read_text(encoding="utf-8-sig"))
    stimulus = meta["stimulus"]
    assert meta["termination"] == termination
    assert meta["participant"]["subject"] == subject
    assert np.isclose(float(stimulus["velocity_m_s"]) * 100, speed)
    assert stimulus["waveform"] == "ap_constant_velocity_pair"
    assert stimulus["duration_s"] == DURATION
    quest = pd.read_csv(source("quest.csv"), usecols=["pc_mapped_time_s", "stimulus_elapsed_s"])
    force = pd.read_csv(source("combalance.csv"), usecols=FORCE_COLUMNS)
    qt, qe = quest.to_numpy().T
    ft, fx, fy, fz, mx, my = force.to_numpy().T
    assert all(np.isfinite(a).all() for a in (qt, qe, ft, fx, fy, fz, mx, my))
    assert all((np.diff(a) > 0).all() for a in (qt, qe, ft))
    slope, offset = np.polyfit(qt - qt[0], qe, 1)
    elapsed = (ft - qt[0]) * slope + offset
    end = DURATION if termination == "complete" else qe[-1]
    keep = (elapsed >= 0) & (elapsed <= end) & (fz > 20)
    z = -float(meta["device_parameters"]["FpAz0"])
    xy = 1000 * np.column_stack((-my[keep] + z * fx[keep],
                                mx[keep] - z * fy[keep])) / fz[keep, None]
    t = elapsed[keep]
    assert t[0] < .05 and end - t[-1] < .05
    assert np.isfinite(xy).all() and len(t) >= 99 * end
    segments = np.stack((xy[:-1], xy[1:]), axis=1)
    adjacent = (np.diff(np.flatnonzero(keep)) == 1) & (np.diff(t) < .05)
    number = int(meta["participant"]["trial_number"])
    print(subject, speed, number, len(t), round(t[-1], 3),
          xy.min(axis=0).round(1), xy.max(axis=0).round(1), flush=True)
    return Trial(subject, speed, number, t, xy, segments[adjacent],
                 ((t[:-1] + t[1:]) / 2)[adjacent], folder, termination)


def load_trials():
    pattern = re.compile(
        r"20261207_(\w+)_94s_ap_constant_(\d+)cm_s_forward_backward_(\d+)"
    )
    trials = {}
    for folder in sorted((RECORDINGS / "saved").glob("20261207_*")):
        match = pattern.fullmatch(folder.name)
        if match is None:
            continue
        subject, speed_label, number_label = match.groups()
        speed = int(speed_label)
        assert subject in SUBJECTS and speed in SPEEDS
        key = (subject, speed)
        assert key not in trials, key
        trial = read_trial(folder, f"{folder.name}_", subject, speed, "complete")
        assert trial.number == int(number_label)
        trials[key] = trial
    expected = {(subject, speed) for subject in SUBJECTS for speed in SPEEDS}
    assert expected - trials.keys() == {("seguchi", 5)}
    unfinished = RECORDINGS / (
        "session-20261207-195433-38fc0b/trials/8eb0f46a-a1e2-46f6-95ae-67f496e1de40"
    )
    return trials, read_trial(unfinished, "", "seguchi", 1, "pc-stop")


def limits(trials):
    values = np.concatenate([trial.xy for trial in trials])
    low, high = values.min(axis=0), values.max(axis=0)
    middle = (low + high) / 2
    half = max(high - low) * .55
    return [(c - half, c + half) for c in middle]


def draw(ax, trial, axes_limits, linewidth):
    ax.set(xlim=axes_limits[0], ylim=axes_limits[1], aspect="equal")
    ax.set_axisbelow(True)
    ax.grid(color="#d7dfe6", linewidth=.55)
    ax.xaxis.set_major_locator(MultipleLocator(25))
    ax.yaxis.set_major_locator(MultipleLocator(25))
    lc = LineCollection(trial.segments, cmap=CMAP, norm=NORM, linewidths=linewidth)
    lc.set_array(trial.segment_time)
    ax.add_collection(lc)
    ax.scatter(*trial.xy[0], s=32, facecolor="white", edgecolor="#1b2631",
               marker="o", linewidth=.8, zorder=4)
    ax.scatter(*trial.xy[-1], s=30, facecolor="#1b2631", edgecolor="white",
               marker="s", linewidth=.6, zorder=5)


def legend(fig, y):
    handles = [
        Line2D([], [], marker="o", linestyle="", mfc="white", mec="#1b2631", label="開始"),
        Line2D([], [], marker="s", linestyle="", mfc="#1b2631", mec="white", label="最後の記録点"),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.95, y),
               ncol=2, frameon=False, borderaxespad=0)


def colorbar(fig, cax, orientation="horizontal"):
    scale = plt.cm.ScalarMappable(norm=NORM, cmap=CMAP)
    bar = fig.colorbar(scale, cax=cax, orientation=orientation,
                       ticks=[0, 20, 40, 60, 80, 94])
    bar.set_label("刺激開始からの経過時間 (秒)", labelpad=5)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2.5)


def overview(trials, axes_limits):
    fig, axes = plt.subplots(6, 5, figsize=(15, 17), sharex=True, sharey=True)
    fig.subplots_adjust(left=.13, bottom=.12, right=.965, top=.905, hspace=.25, wspace=.14)
    fig.text(.13, .969, "床面COP軌跡", fontsize=26, weight="bold")
    fig.text(.13, .943, "2026年12月7日   前後方向の等速視覚刺激   6名・29完了試行", fontsize=13)
    legend(fig, .955)
    for col, speed in enumerate(SPEEDS):
        axes[0, col].set_title(f"{speed:g} cm/s", fontsize=14, pad=11, weight="bold")
    for row, (subject, name) in enumerate(SUBJECTS.items()):
        bounds = axes[row, 0].get_position()
        fig.text(.091, (bounds.y0 + bounds.y1) / 2, name, ha="right",
                 va="center", fontsize=13, weight="bold")
        for col, speed in enumerate(SPEEDS):
            ax = axes[row, col]
            trial = trials.get((subject, speed))
            if trial is None:
                ax.set(xlim=axes_limits[0], ylim=axes_limits[1], aspect="equal")
                ax.set_facecolor("#f2f4f6")
                ax.text(.5, .5, "欠測", color="#566575", transform=ax.transAxes,
                        ha="center", va="center")
                ax.tick_params(left=False, bottom=False, labelleft=False)
                continue
            draw(ax, trial, axes_limits, .74)
            ax.tick_params(labelsize=8, length=2)
            ax.text(.04, .95, f"{trial.number:03d}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=8, color="#435364",
                    bbox={"facecolor": "white", "alpha": .92, "edgecolor": "none", "pad": 1.5})
    fig.text(.04, .53, "前後 COP (mm)", rotation=90, va="center", ha="center", fontsize=13)
    fig.text(.55, .092, "左右 COP (mm)", ha="center", fontsize=13)
    colorbar(fig, fig.add_axes([.29, .054, .52, .013]))
    fig.text(.13, .018, "各パネル左上は収録時の試行番号。全パネルで座標範囲と時間の色尺度を共通化。",
             fontsize=10)
    fig.savefig(OUTPUT / "planar_cop_20261207_overview.png", dpi=200)
    plt.close(fig)


def single(trial, axes_limits):
    complete = trial.termination == "complete"
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    fig.subplots_adjust(left=.15, right=.90, bottom=.22, top=.81)
    fig.text(.15, .935, f"{SUBJECTS[trial.subject]}  {trial.speed:g} cm/s", fontsize=21, weight="bold")
    if complete:
        detail = f"収録試行 {trial.number:03d}   2026年12月7日"
    else:
        detail = f"中断記録   {trial.time[-1]:.1f}秒まで   2026年12月7日"
    fig.text(.15, .882, detail, fontsize=11)
    draw(ax, trial, axes_limits, .9)
    ax.set(xlabel="左右 COP (mm)", ylabel="前後 COP (mm)")
    colorbar(fig, fig.add_axes([.26, .116, .53, .025]))
    legend(fig, .045)
    with BytesIO() as buffer:
        fig.savefig(buffer, dpi=180, format="png")
        plt.close(fig)
        return buffer.getvalue()


def main():
    trials, unfinished = load_trials()
    axes_limits = limits(trials.values())
    overview(trials, axes_limits)
    notes = [
        "2026年12月7日 床面COP軌跡",
        "",
        "6名の完了・保存試行29件。瀬口の5 cm/sは欠測。",
        "瀬口の1 cm/sは中断記録で、参考図として別に収録（記録末尾は約54.6秒）。",
        "図の番号は収録時の試行番号。",
        "",
        "座標は床反力計の接触面に換算した左右・前後COP（mm）。",
        "既存の2611/261128/plot_cop_trajectories.pyと同じ換算式を使用。",
        "ML = 1000*(-My + z*Fx)/Fz、AP = 1000*(Mx - z*Fy)/Fz、z = -FpAz0。",
        "刺激経過時間はQuestのPC換算時刻から線形変換した床反力時刻。取得・表示の絶対遅延は未校正。",
        "刺激開始から94秒までの100 Hz記録のうちFz > 20 Nを使用。平滑化・中心化なし。",
        "完了試行は座標範囲を共通化。参考図には独自の座標範囲を使用。色は全図で0–94秒。",
        "",
        "個別図と元データのフォルダー",
    ]
    zip_path = OUTPUT / "planar_cop_20261207_individual.zip"
    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as archive:
        for subject in SUBJECTS:
            for speed in SPEEDS:
                trial = trials.get((subject, speed))
                if trial is None:
                    continue
                name = f"{subject}/{speed:03d}cms_trial{trial.number:03d}.png"
                archive.writestr(name, single(trial, axes_limits))
                notes.append(f"{name}  ←  {trial.folder.relative_to(RECORDINGS).as_posix()}")
        name = "supplement/seguchi_001cms_interrupted.png"
        archive.writestr(name, single(unfinished, limits([unfinished])))
        notes.append(f"{name}  ←  {unfinished.folder.relative_to(RECORDINGS).as_posix()}")
        archive.writestr("README.txt", ("\n".join(notes) + "\n").encode("utf-8-sig"))
    with ZipFile(zip_path) as archive:
        assert archive.testzip() is None
        assert sum(p.endswith(".png") for p in archive.namelist()) == 30


if __name__ == "__main__":
    main()
