"""Plot recorded stimulus velocity and 5 Hz low-pass AP COP for 29 trials."""
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image
from scipy.signal import butter, sosfiltfilt

from plot_planar_cop import OUTPUT, RECORDINGS, SPEEDS, SUBJECTS, np, pd, plt
from plot_planar_cop_steady25 import STYLES, WINDOWS, add_legend, load_completed


def read_velocity(trial):
    path = trial.folder / f"{trial.folder.name}_quest.csv"
    record = pd.read_csv(path, usecols=["stimulus_elapsed_s", "ap_velocity_m_s"])
    time = record["stimulus_elapsed_s"].to_numpy()
    velocity = record["ap_velocity_m_s"].to_numpy() * 100
    assert np.isfinite(velocity).all() and (np.diff(time) > 0).all()
    assert time[0] < .02 and 94 - .02 < time[-1] <= 94
    for direction, (start, end) in WINDOWS.items():
        mask = (time >= start) & (time < end)
        assert mask.sum() > 2200
        target = trial.speed if direction == "forward" else -trial.speed
        assert np.allclose(velocity[mask], target)
    return time, velocity


def filter_cop(trial):
    dt = np.diff(trial.time)
    sample_step = np.median(dt)
    assert np.allclose(dt, sample_step, rtol=.002, atol=0), trial.folder
    assert 99 < 1 / sample_step < 101
    sos = butter(4, 5, fs=1 / sample_step, btype="lowpass", output="sos")
    position = sosfiltfilt(sos, trial.xy[:, 1])
    velocity = np.gradient(position, trial.time, edge_order=2)
    assert np.isfinite(position).all() and np.isfinite(velocity).all()
    return position, velocity


def draw(axes, trial, stimulus, cop, speed, cop_limit, velocity_limit, overview=False):
    speed_ax, cop_ax, velocity_ax = axes
    speed_ax.set(xlim=(0, 94), ylim=(-speed * 1.2, speed * 1.2), yticks=[-speed, 0, speed])
    cop_ax.set(xlim=(0, 94), ylim=(-cop_limit, cop_limit))
    cop_ax.set_yticks([-50, 0, 50] if overview else np.arange(-cop_limit, cop_limit + 1, 25))
    velocity_ax.set(xlim=(0, 94), ylim=(-velocity_limit, velocity_limit),
                    yticks=[-velocity_limit, 0, velocity_limit],
                    xticks=[0, 20, 40, 60, 80, 94])
    speed_ax.tick_params(labelbottom=False)
    cop_ax.tick_params(labelbottom=False)
    if trial is None:
        for ax in axes:
            ax.set_facecolor("#f2f4f6")
            ax.set_xticks([])
            ax.set_yticks([])
        cop_ax.text(.5, .5, "欠測", transform=cop_ax.transAxes, ha="center", va="center")
        return
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(color="#d8e1e8", linewidth=.55)
        ax.axhline(0, color="#98a7b4", lw=.7, zorder=1)
        ax.tick_params(labelsize=8 if overview else 10, length=2.5)
        for direction, (start, end) in WINDOWS.items():
            ax.axvspan(start, end, color=STYLES[direction][0], alpha=.105, lw=0, zorder=0)
    speed_ax.plot(*stimulus, color="#273441", lw=1, zorder=2)
    position, velocity = cop
    cop_ax.plot(trial.time, position, color="#263a53", lw=.8 if overview else 1, zorder=2)
    velocity_ax.plot(trial.time, velocity, color="#263a53", lw=.62 if overview else .8, zorder=2)


def overview(trials, stimuli, filtered_cop, cop_limit, velocity_limit):
    fig = plt.figure(figsize=(17, 22))
    grid = fig.add_gridspec(6, 5, left=.145, right=.967, bottom=.066, top=.866,
                            hspace=.35, wspace=.27)
    fig.text(.145, .963, "刺激速度・前後COP・前後COP速度の時刻歴", fontsize=26, weight="bold")
    fig.text(.145, .935, "2026年12月7日   6名・29試行   上段  刺激速度 (cm/s)   中段  前後COP (mm)   下段  前後COP速度 (mm/s)",
             fontsize=11)
    add_legend(fig, .144, .923)
    for row, (subject, name) in enumerate(SUBJECTS.items()):
        bounds = grid[row, 0].get_position(fig)
        fig.text(.095, .5 * (bounds.y0 + bounds.y1), name, ha="right", va="center",
                 fontsize=13, weight="bold")
        for col, speed in enumerate(SPEEDS):
            subgrid = grid[row, col].subgridspec(3, 1, height_ratios=(1, 1.35, 1.35), hspace=.16)
            speed_ax = fig.add_subplot(subgrid[0])
            cop_ax = fig.add_subplot(subgrid[1], sharex=speed_ax)
            velocity_ax = fig.add_subplot(subgrid[2], sharex=speed_ax)
            key = subject, speed
            trial = trials.get(key)
            draw((speed_ax, cop_ax, velocity_ax), trial, stimuli.get(key), filtered_cop.get(key),
                 speed, cop_limit, velocity_limit, overview=True)
            if row == 0:
                speed_ax.set_title(f"{speed} cm/s", fontsize=14, pad=12, weight="bold")
            if trial is not None:
                speed_ax.text(.04, .93, f"{trial.number:03d}", transform=speed_ax.transAxes,
                              ha="left", va="top", fontsize=8,
                              bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    fig.text(.55, .036, "刺激開始からの経過時間 (秒)", ha="center", fontsize=13)
    fig.text(.145, .014, "前後COPに5 Hzローパス（4次Butterworth、ゼロ位相）を適用し、時間微分して速度を算出。",
             fontsize=10)
    fig.savefig(OUTPUT / "planar_cop_20261207_timeseries_lowpass_5hz_overview.png", dpi=185)
    plt.close(fig)


def individual(trial, stimulus, cop, cop_limit, velocity_limit):
    fig, axes = plt.subplots(
        3, 1, figsize=(9, 8), sharex=True, height_ratios=(1, 1.35, 1.35)
    )
    speed_ax, cop_ax, velocity_ax = axes
    fig.subplots_adjust(left=.17, right=.955, bottom=.115, top=.815, hspace=.17)
    fig.text(.17, .947, f"{SUBJECTS[trial.subject]}  {trial.speed} cm/s", fontsize=21, weight="bold")
    fig.text(.17, .905, f"収録試行 {trial.number:03d}   2026年12月7日", fontsize=11)
    add_legend(fig, .169, .889)
    draw(axes, trial, stimulus, cop, trial.speed, cop_limit, velocity_limit)
    speed_ax.set_ylabel("刺激速度 (cm/s)")
    cop_ax.set_ylabel("前後 COP (mm)")
    velocity_ax.set_ylabel("前後 COP 速度 (mm/s)")
    velocity_ax.set_xlabel("刺激開始からの経過時間 (秒)")
    fig.align_ylabels()
    fig.text(.17, .033, "前後COPに5 Hzローパス（4次Butterworth、ゼロ位相）を適用してから時間微分。", fontsize=9)
    with BytesIO() as buffer:
        fig.savefig(buffer, dpi=180, format="png")
        plt.close(fig)
        return buffer.getvalue()


def main():
    trials = load_completed()
    stimuli = {key: read_velocity(trial) for key, trial in trials.items()}
    filtered_cop = {key: filter_cop(trial) for key, trial in trials.items()}
    cop_limit = 25 * int(np.ceil(max(np.max(np.abs(t.xy[:, 1])) for t in trials.values()) / 25))
    velocity_limit = 10 * int(np.ceil(max(np.max(np.abs(v)) for _, v in filtered_cop.values()) / 10))
    overview(trials, stimuli, filtered_cop, cop_limit, velocity_limit)
    notes = [
        "2026年12月7日 刺激速度・前後COP・前後COP速度の時刻歴",
        "6名・完了29試行。瀬口の5 cm/sは欠測。",
        "上段はQuestのap_velocity_m_sをcm/sに換算した実記録。正が前進、負が後進。",
        "中段は床反力計の原点を基準とした前後COP (mm)。平均除去なし。",
        "前後COPに設計カットオフ5 Hzの4次Butterworthローパスを往復適用（ゼロ位相）。",
        "下段はフィルタ後の前後COPを元の約100 Hz時刻で数値微分した符号付き速度 (mm/s)。",
        "刺激開始から94秒までを表示。赤背景は11–36秒、青背景は63–88秒。",
        "COPの時刻はQuestのPC換算時刻と床反力のPC推定時刻から位置合わせ。",
        "",
        "個別図と元データ",
    ]
    output = OUTPUT / "planar_cop_20261207_timeseries_lowpass_5hz_individual.zip"
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for key, trial in trials.items():
            name = f"{trial.subject}/{trial.speed:03d}cms_trial{trial.number:03d}.png"
            archive.writestr(name, individual(trial, stimuli[key], filtered_cop[key], cop_limit, velocity_limit))
            notes.append(f"{name}  ←  {trial.folder.relative_to(RECORDINGS).as_posix()}")
        archive.writestr("README.txt", ("\n".join(notes) + "\n").encode("utf-8-sig"))
    with ZipFile(output) as archive:
        images = [name for name in archive.namelist() if name.endswith(".png")]
        assert len(images) == 29 and archive.testzip() is None
        for name in images:
            with Image.open(BytesIO(archive.read(name))) as image:
                image.verify()


if __name__ == "__main__":
    main()
