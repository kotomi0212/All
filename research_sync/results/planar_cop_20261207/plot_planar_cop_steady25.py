"""Plot the last 25 seconds of both steady visual-motion blocks."""
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from plot_planar_cop import (
    Line2D, LineCollection, MultipleLocator, OUTPUT, RECORDINGS, SPEEDS, SUBJECTS,
    limits, np, pd, plt, read_trial,
)

WINDOWS = {"forward": (11, 36), "backward": (63, 88)}
STYLES = {"forward": ("#cd302e", "前進映像  11–36秒"),
          "backward": ("#2256bb", "後進映像  63–88秒")}


def load_completed():
    trials = {}
    for (subject, speed) in ((s, v) for s in SUBJECTS for v in SPEEDS):
        matches = list((RECORDINGS / "saved").glob(
            f"20261207_{subject}_94s_ap_constant_{speed}cm_s_forward_backward_*"
        ))
        if (subject, speed) == ("seguchi", 5):
            assert not matches
            continue
        folder, = matches
        trial = read_trial(folder, f"{folder.name}_", subject, speed, "complete")
        trials[subject, speed] = trial
    assert len(trials) == 29
    return trials


def motion_paths(trial):
    prefix = trial.folder / trial.folder.name
    meta = json.loads(prefix.with_name(f"{prefix.name}_metadata.json").read_text(encoding="utf-8-sig"))
    quest = pd.read_csv(prefix.with_name(f"{prefix.name}_quest.csv"),
                        usecols=["stimulus_elapsed_s", "ap_velocity_m_s"])
    intervals = {}
    for block in meta["stimulus"]["motion_blocks"]:
        direction = block["direction"]
        steady_start, end = block["analysis_interval_s"]
        start = end - 25
        assert end - steady_start == 30 and (start, end) == WINDOWS[direction]
        quest_mask = quest.stimulus_elapsed_s.between(start, end, inclusive="left")
        assert np.allclose(quest.loc[quest_mask, "ap_velocity_m_s"], block["velocity_m_s"])
        sample_mask = (trial.time >= start) & (trial.time <= end)
        assert 2498 <= sample_mask.sum() <= 2502
        delta = np.diff(trial.time)
        segment_end = trial.time[1:][delta < .05]
        segment_start = trial.time[:-1][delta < .05]
        assert len(segment_start) == len(trial.segments)
        mask = (segment_start >= start) & (segment_end <= end)
        intervals[direction] = trial.segments[mask]
    assert intervals.keys() == WINDOWS.keys()
    return intervals


def draw(ax, paths, axes_limits, width):
    ax.set(xlim=axes_limits[0], ylim=axes_limits[1], aspect="equal")
    if paths is None:
        ax.set_facecolor("#f2f4f6")
        ax.text(.5, .5, "欠測", color="#566575", transform=ax.transAxes,
                ha="center", va="center")
        ax.tick_params(left=False, bottom=False, labelleft=False)
        return
    ax.set_axisbelow(True)
    ax.grid(color="#d7dfe6", linewidth=.55)
    ax.xaxis.set_major_locator(MultipleLocator(25))
    ax.yaxis.set_major_locator(MultipleLocator(25))
    for direction, (color, _) in STYLES.items():
        ax.add_collection(LineCollection(paths[direction], colors=color, linewidths=width))


def add_legend(fig, x, y):
    handles = [Line2D([], [], color=color, label=label, linewidth=2)
               for color, label in STYLES.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x, y),
               ncol=2, frameon=False, borderaxespad=0)


def overview(trials, paths, axes_limits):
    fig, axes = plt.subplots(6, 5, figsize=(15, 17), sharex=True, sharey=True)
    fig.subplots_adjust(left=.13, right=.965, top=.889, bottom=.075, hspace=.25, wspace=.14)
    fig.text(.13, .967, "定常区間の床面COP軌跡", fontsize=25, weight="bold")
    fig.text(.13, .942, "2026年12月7日   前進・後進の各定常30秒のうち後半25秒   6名・29試行",
             fontsize=13)
    add_legend(fig, .128, .929)
    for col, speed in enumerate(SPEEDS):
        axes[0, col].set_title(f"{speed:g} cm/s", fontsize=14, pad=10, weight="bold")
    for row, (subject, name) in enumerate(SUBJECTS.items()):
        bounds = axes[row, 0].get_position()
        fig.text(.091, (bounds.y0 + bounds.y1) / 2, name, ha="right",
                 va="center", fontsize=13, weight="bold")
        for col, speed in enumerate(SPEEDS):
            key = (subject, speed)
            ax = axes[row, col]
            draw(ax, paths.get(key), axes_limits, .72)
            if key in trials:
                ax.tick_params(labelsize=8, length=2)
                ax.text(.04, .95, f"{trials[key].number:03d}", transform=ax.transAxes,
                        ha="left", va="top", fontsize=8,
                        bbox={"facecolor": "white", "alpha": .92, "edgecolor": "none", "pad": 1.5})
    fig.text(.04, .51, "前後 COP (mm)", rotation=90, va="center", ha="center", fontsize=13)
    fig.text(.55, .045, "左右 COP (mm)", ha="center", fontsize=13)
    fig.text(.13, .014, "秒数は刺激開始からの経過時間。各パネル左上は収録時の試行番号。", fontsize=10)
    fig.savefig(OUTPUT / "planar_cop_20261207_steady25_overview.png", dpi=200)
    plt.close(fig)


def individual(trial, paths, axes_limits):
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    fig.subplots_adjust(left=.15, right=.90, bottom=.13, top=.79)
    fig.text(.15, .935, f"{SUBJECTS[trial.subject]}  {trial.speed:g} cm/s", fontsize=21, weight="bold")
    fig.text(.15, .88, f"定常後半25秒   収録試行 {trial.number:03d}   2026年12月7日", fontsize=10)
    add_legend(fig, .149, .864)
    draw(ax, paths, axes_limits, .9)
    ax.set(xlabel="左右 COP (mm)", ylabel="前後 COP (mm)")
    fig.text(.15, .045, "秒数は刺激開始からの経過時間。", fontsize=9)
    with BytesIO() as buffer:
        fig.savefig(buffer, dpi=180, format="png")
        plt.close(fig)
        return buffer.getvalue()


def main():
    trials = load_completed()
    paths = {key: motion_paths(trial) for key, trial in trials.items()}
    axes_limits = limits(trials.values())
    overview(trials, paths, axes_limits)
    notes = [
        "2026年12月7日 定常区間の床面COP軌跡",
        "6名、完了29試行。瀬口の5 cm/sは欠測。",
        "前進映像（赤）は刺激開始から11–36秒、後進映像（青）は63–88秒。",
        "設定上の定常区間（6–36秒、58–88秒）から各後半25秒を抽出。",
        "座標は全試行・全時間のCOP軌跡図と同じ範囲。平滑化・中心化なし。",
        "",
        "個別図と元データ",
    ]
    output = OUTPUT / "planar_cop_20261207_steady25_individual.zip"
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for key, trial in trials.items():
            name = f"{trial.subject}/{trial.speed:03d}cms_trial{trial.number:03d}.png"
            archive.writestr(name, individual(trial, paths[key], axes_limits))
            notes.append(f"{name}  ←  {trial.folder.relative_to(RECORDINGS).as_posix()}")
        archive.writestr("README.txt", ("\n".join(notes) + "\n").encode("utf-8-sig"))
    with ZipFile(output) as archive:
        images = [item for item in archive.namelist() if item.endswith(".png")]
        assert len(images) == 29 and archive.testzip() is None
        for item in images:
            with Image.open(BytesIO(archive.read(item))) as image:
                image.verify()


if __name__ == "__main__":
    main()
