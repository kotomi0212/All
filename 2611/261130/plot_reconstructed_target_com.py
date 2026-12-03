"""Plot same-time VR velocity and inverse-model target COM motion for bands 2–3."""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.signal import butter, savgol_filter, sosfiltfilt

from plot_grid_ap_com import DEFAULT_DELAY, OUTPUT, RATE, SOURCE, source_file


DESTINATION = OUTPUT / "reconstructed_target_com"
KP_NORM = 10.53
KD_NORM = 3.97
GRAVITY = 9.80665
CUTOFF_HZ = 0.70
FILTER_ORDER = 6
DERIVATIVE_WINDOW = 9
DERIVATIVE_DEGREE = 6
TIME_COLOR = Normalize(10, 95)
METRICS = (
    ("target_com_velocity_m_s", "velocity", r"$\dot{\bar{x}}_b(t)$ [mm/s]", "Target COM velocity"),
    ("target_com_acceleration_m_s2", "acceleration", r"$\ddot{\bar{x}}_b(t)$ [mm/s²]", "Target COM acceleration"),
)
CP_METRICS = (
    ("target_com_position_from_baseline_m", "position", r"$\Delta\bar{x}_b(t)$ [mm]", "Equilibrium COM displacement"),
    METRICS[0],
)


def reconstruct(time, position, gravity_over_inertia, delay, orders=(1, 2)):
    """Apply the fixed-support inverse of the body and delayed PD blocks."""
    if not np.allclose(np.diff(time), 1 / RATE, rtol=0, atol=1e-8):
        raise ValueError(f"Expected an aligned {RATE} Hz COM time axis")
    sos = butter(FILTER_ORDER, CUTOFF_HZ, fs=RATE, output="sos")
    smooth = sosfiltfilt(sos, position)
    derivatives = [smooth, *(
        savgol_filter(smooth, DERIVATIVE_WINDOW, DERIVATIVE_DEGREE, deriv=order, delta=1 / RATE)
        for order in range(1, max(orders) + 3)
    )]
    half_window = DERIVATIVE_WINDOW // 2
    interior = slice(half_window, -half_window)
    future = time + delay

    def advance(values):
        return np.interp(future, time[interior], values[interior], left=np.nan, right=np.nan)

    targets = []
    for order in orders:
        current, first, second = derivatives[order:order + 3]
        target = current + (KD_NORM * first + advance(second - gravity_over_inertia * current)) / KP_NORM
        target[:half_window] = np.nan
        targets.append(target)
    return targets


def load_trial(row, condition, metrics=METRICS, orders=(1, 2)):
    folder = SOURCE / row.trial
    meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))
    stimulus = meta["stimulus"]
    if condition != (stimulus["band"], stimulus["direction"]):
        raise ValueError(f"Sweep metadata disagrees with the previous report for {row.trial}")
    band, direction = condition
    mass = meta["weight_estimate"]["body_mass_kg"]
    height = meta["participant"]["height_cm"] / 100
    mb, lb, jb = .978 * mass, .513 * height, .0473 * mass * height**2
    inertia = jb / lb + mb * lb

    data = pd.read_csv(OUTPUT / f"{row.trial}.csv", usecols=["t_s", "vr_ap_m_s", "com_ap_minus_baseline_m"])
    time = data.t_s.to_numpy()
    targets = reconstruct(
        time, data.com_ap_minus_baseline_m.to_numpy(), mb * GRAVITY / inertia, DEFAULT_DELAY, orders
    )
    for (column, _, _, _), target in zip(metrics, targets):
        data[column] = target
    data["t_com_delayed_term_s"] = time + DEFAULT_DELAY
    valid = data.loc[(data.t_s >= row.start_s) & (data.t_s < row.end_s)].dropna()
    if valid.empty or not np.isfinite(valid.to_numpy()).all():
        raise ValueError(f"No finite aligned reconstruction for {row.trial}")
    number = meta["participant"]["trial_number"]
    return valid.assign(trial=row.trial, subject=row.subject, band=band, direction=direction,
                        trial_number=number)


def plot_sheet(data, direction, metric, destination):
    column, name, ylabel, title = metric
    groups = list(data.loc[data.direction == direction].groupby("band"))
    trials_per_band = max(band_data.trial.nunique() for _, band_data in groups)
    fig, axes = plt.subplots(len(groups), trials_per_band, squeeze=False, sharex=True, sharey=True,
                             figsize=(3 * trials_per_band, 5.8), layout="constrained")
    fig.suptitle(f"{direction.upper()} sweep  |  Visual stimulus velocity vs. {title[0].lower() + title[1:]}",
                 fontsize=15)
    fig.supxlabel(r"Visual stimulus velocity $\dot{X}_{\mathrm{VR}}(t)$ [mm/s]")
    fig.supylabel(ylabel)
    for band_axes, (band, band_data) in zip(axes, groups):
        trials = band_data.sort_values(["subject", "trial_number", "t_s"]).groupby("trial", sort=False)
        for ax, (_, trial) in zip(band_axes, trials):
            row = trial.iloc[0]
            scatter = ax.scatter(1000 * trial.vr_ap_m_s, 1000 * trial[column], c=trial.t_s,
                                 norm=TIME_COLOR, cmap="viridis", s=3, alpha=.48, linewidths=0)
            ax.set_title(f"Band {band} · {row.subject} · {row.trial_number:03d}", fontsize=10)
            ax.axvline(0, color="#aab4ba", lw=.6, zorder=0)
            ax.axhline(0, color="#aab4ba", lw=.6, zorder=0)
            ax.grid(color="#e2e7ea", linewidth=.55)
            ax.set_axisbelow(True)
            ax.xaxis.set_major_locator(MaxNLocator(5, symmetric=True))
            ax.yaxis.set_major_locator(MaxNLocator(5, symmetric=True))
        for ax in band_axes[len(trials):]:
            ax.set_visible(False)
    # Match both direction sheets within each output quantity, retaining all points.
    axes[0, 0].set_xlim(np.array([-1, 1]) * 1050 * data.vr_ap_m_s.abs().max())
    axes[0, 0].set_ylim(np.array([-1, 1]) * 1050 * data[column].abs().max())
    fig.colorbar(scatter, ax=axes, label="Time from stimulus onset [s]", shrink=.86, pad=.02)
    fig.savefig(destination / f"{name}_{direction}.png", dpi=180)
    plt.close(fig)


def write_report(data, metrics, destination, cp_model):
    sections = []
    for _, name, _, title in metrics:
        panels = []
        for direction in ("up", "down"):
            filename = f"{name}_{direction}.png"
            count = data.loc[data.direction == direction, "trial"].nunique()
            panels.append(f'<h3>{direction.upper()}（{count}試行）</h3>'
                          f'<a href="{filename}"><img src="{filename}" alt="{direction.upper()} — {title}"></a>')
        sections.append(f'<section id="{name}"><h2>{title}</h2>{"".join(panels)}</section>')

    nav = " ／ ".join(f'<a href="#{name}">{title}</a>' for _, name, _, title in metrics)
    model_note = """<p>添付図の CP(s)=k<sub>p</sub>P(s)e<sup>−t<sub>d</sub>s</sup> /
［1+(k<sub>p</sub>+k<sub>d</sub>s)P(s)e<sup>−t<sub>d</sub>s</sup>］を使用。
CP<sup>−1</sup>X<sub>b</sub> は平衡重心位置、s CP<sup>−1</sup>X<sub>b</sub> は平衡重心速度に対応します。
変位は既存の100秒静止立位の基準からの差です。</p>""" if cp_model else """<p>積分器 1/s を含む
G<sup>−1</sup> の出力は目標COM速度に対応し、その時間微分は目標COM加速度です。</p>"""

    (destination / "index.html").write_text(f"""<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>VR速度と逆推定した目標COMの散布図</title>
<style>
body{{font:16px/1.6 sans-serif;color:#203846;max-width:1500px;margin:24px auto;padding:0 18px}}
a{{color:#165b80}} img{{display:block;width:100%;height:auto}} h3{{margin-bottom:4px}}
</style>
<h1>VR速度と逆推定した目標COMの散布図</h1>
<p>前回のボード線図と同じBand 2・3の{data.trial.nunique()}試行。各点は同一時刻、色は刺激開始からの秒数です。
解析区間は10秒以上95秒未満です。各量の軸範囲はUPとDOWNで共通です。</p>
<nav>{nav} ／ <a href="points.csv">散布点CSV（SI単位）</a></nav>
{''.join(sections)}
<h2>逆推定</h2>
{model_note}
<p>身体モデルは P(s)=1/(As²−m<sub>b</sub>g)、A=J<sub>b</sub>/l<sub>b</sub>+m<sub>b</sub>l<sub>b</sub>。
前回のCOM推定と同じ身体係数（m<sub>b</sub>=0.978M、l<sub>b</sub>=0.513H、J<sub>b</sub>=0.0473MH²）、
正規化ゲイン K<sub>p</sub>=10.53、K<sub>d</sub>=3.97、遅延 t<sub>d</sub>={DEFAULT_DELAY} 秒を使用しました。</p>
<p>100 HzのCOM変位にカットオフ {CUTOFF_HZ:.2f} Hz・{FILTER_ORDER}次のButterworthフィルターを往復適用し、
9点・6次のSavitzky–Golay微分を使用しました。遅延項のCOMだけを時刻 t+t<sub>d</sub> で線形補間し、
刺激速度は時刻 t の記録値を使用しました。フィルターの端点から離れた既存の解析区間を使い、遅延項は補外していません。</p>
</html>
""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cp", action="store_true", help="Export equilibrium position and velocity using CP(s)")
    cp_model = parser.parse_args().cp
    metrics, orders = (CP_METRICS, (0, 1)) if cp_model else (METRICS, (1, 2))
    destination = OUTPUT / "reconstructed_equilibrium_com_cp" if cp_model else DESTINATION
    previous = pd.read_csv(OUTPUT / "sweep_bode_band2_3.csv", usecols=["trial", "band", "direction"])
    conditions = previous.drop_duplicates().set_index("trial")
    summary = pd.read_csv(OUTPUT / "summary.csv").set_index("trial").loc[conditions.index].reset_index()
    data = pd.concat(
        [load_trial(row, tuple(conditions.loc[row.trial]), metrics, orders) for row in summary.itertuples()],
        ignore_index=True,
    )
    destination.mkdir(exist_ok=True)
    columns = ["trial", "subject", "trial_number", "band", "direction", "t_s", "t_com_delayed_term_s",
               "vr_ap_m_s", *(metric[0] for metric in metrics)]
    data[columns].to_csv(destination / "points.csv", index=False, float_format="%.10g")
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "stix"})
    for metric in metrics:
        for direction in ("up", "down"):
            plot_sheet(data, direction, metric, destination)
    write_report(data, metrics, destination, cp_model)
    print(data.groupby(["band", "direction"]).trial.agg(["nunique", "size"]))
    print(destination)


if __name__ == "__main__":
    main()
