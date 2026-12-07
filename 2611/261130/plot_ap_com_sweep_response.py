"""Estimate the AP COM velocity response to a recorded logarithmic sweep."""

import argparse
from html import escape
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from plot_grid_ap_com import OUTPUT, SOURCE, source_file


WINDOW_CYCLES = 4
CENTER_STEP_CYCLES = 1


def local_coherence(cycles, local_time, samples, center, trend_slope):
    """Estimate magnitude-squared coherence from four chirp-tracked cycles."""
    detrended = samples - (local_time - local_time.mean())[:, None] * trend_slope
    first_cycle = center - WINDOW_CYCLES / 2
    amplitudes = []
    for offset in range(WINDOW_CYCLES):
        start = first_cycle + offset
        keep = (cycles >= start) & (cycles < start + 1)
        phase = 2 * np.pi * cycles[keep]
        design = np.column_stack([np.ones(len(phase)), np.cos(phase), np.sin(phase)])
        coefficients = np.linalg.lstsq(design, detrended[keep], rcond=None)[0]
        amplitudes.append(coefficients[1] - 1j * coefficients[2])
    x, y = np.array(amplitudes).T
    power = np.vdot(x, x).real * np.vdot(y, y).real
    return float(np.clip(abs(np.vdot(x, y)) ** 2 / power, 0, 1)) if power > 0 else np.nan


def estimate_response(data, stimulus, *, output_column="com_ap_velocity_m_s"):
    onset = stimulus["onset_s"]
    duration = stimulus["sweep_s"]
    first_hz = stimulus["start_frequency_hz"]
    last_hz = stimulus["end_frequency_hz"]
    rate = np.log(last_hz / first_hz) / duration
    total_cycles = first_hz * np.expm1(rate * duration) / rate

    time = data.t_s.to_numpy()
    samples = data[["vr_ap_m_s", output_column]].to_numpy()
    valid = (time >= onset) & (time <= onset + duration) & np.isfinite(samples).all(axis=1)
    time, samples = time[valid], samples[valid]
    cycles = first_hz * np.expm1(rate * (time - onset)) / rate
    half_window = WINDOW_CYCLES / 2
    centers = np.arange(half_window, total_cycles - half_window, CENTER_STEP_CYCLES)
    rows = []
    for center in centers:
        keep = np.abs(cycles - center) < half_window
        local_time = time[keep]
        phase = 2 * np.pi * cycles[keep]
        offsets = (cycles[keep] - center) / half_window
        root_weight = np.cos(np.pi * offsets / 2)[:, None]
        trend = np.column_stack([np.ones(len(phase)), local_time - local_time.mean()])
        design = np.column_stack([trend, np.cos(phase), np.sin(phase)])
        weighted_samples = samples[keep] * root_weight
        coefficients, residual, _, _ = np.linalg.lstsq(
            design * root_weight, weighted_samples, rcond=None
        )
        _, trend_residual, _, _ = np.linalg.lstsq(
            trend * root_weight, weighted_samples, rcond=None
        )
        input_amplitude, output_amplitude = coefficients[2] - 1j * coefficients[3]
        response = output_amplitude / input_amplitude
        input_r2, output_r2 = 1 - residual / trend_residual
        limits = onset + np.log1p(rate * np.array([center - half_window,
                                                   center, center + half_window]) / first_hz) / rate
        rows.append({
            "frequency_hz": first_hz + rate * center,
            "window_start_s": limits[0],
            "center_s": limits[1],
            "window_end_s": limits[2],
            "real": response.real,
            "imag": response.imag,
            "gain": abs(response),
            "gain_db": 20 * np.log10(abs(response)),
            "phase_deg": np.angle(response, deg=True),
            "local_coherence": local_coherence(cycles[keep], local_time, samples[keep],
                                               center, coefficients[1]),
            "stimulus_amplitude_m_s": abs(input_amplitude),
            "com_velocity_amplitude_m_s": abs(output_amplitude),
            "stimulus_chirp_partial_r2": input_r2,
            "com_velocity_chirp_partial_r2": output_r2,
        })
    return pd.DataFrame(rows).sort_values("frequency_hz")


def draw_phase(ax, response, marker_size):
    frequencies = response.frequency_hz.to_numpy()
    phase = response.phase_deg.to_numpy()
    # Break the line at the ±180° wrap while retaining the estimated points.
    wraps = np.flatnonzero(np.abs(np.diff(phase)) > 180) + 1
    for x, y in zip(np.split(frequencies, wraps), np.split(phase, wraps)):
        ax.plot(x, y, "o-", color="#176488", ms=marker_size, lw=1)
    ax.axhline(0, color="#657077", lw=.65)
    ax.set(ylim=(-190, 190), yticks=[-180, -90, 0, 90, 180])


def plot_response(response, stimulus, output, gain_limits=None):
    frequencies = response.frequency_hz.to_numpy()
    edges = sorted([stimulus["start_frequency_hz"], stimulus["end_frequency_hz"]])
    with plt.rc_context({
        "font.family": "Times New Roman", "font.size": 11, "mathtext.fontset": "stix",
        "xtick.direction": "in", "ytick.direction": "in", "axes.axisbelow": True,
    }):
        fig, (gain_ax, phase_ax) = plt.subplots(2, 1, sharex=True, figsize=(6.6, 5.5),
                                               layout="constrained")
        fig.suptitle("Visual stimulus velocity → AP COM velocity")
        fig.get_layout_engine().set(h_pad=.06)
        for ax in (gain_ax, phase_ax):
            ax.set_xscale("log")
            ax.set_xlim(edges[0] * .98, edges[1] * 1.02)
            ax.axvspan(edges[0], frequencies[0], color="#edf0f2", lw=0)
            ax.axvspan(frequencies[-1], edges[1], color="#edf0f2", lw=0)
            ax.grid(color="#d7dadd", linewidth=.5)
            ax.tick_params(top=True, right=True)
        gain_ax.plot(frequencies, response.gain_db, "o-", color="#176488", ms=3.3, lw=1)
        gain_ax.set(ylabel="Gain [dB]", ylim=gain_limits)
        draw_phase(phase_ax, response, marker_size=3.3)
        phase_ax.set(ylabel="Phase [deg]", xlabel="Frequency [Hz]")
        ticks = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(*edges)
        ticks = ticks[(ticks >= edges[0] - 1e-12) & (ticks <= edges[1] + 1e-12)]
        phase_ax.set_xticks(ticks, labels=[f"{value:.3g}" for value in ticks])
        phase_ax.minorticks_off()
        for extension in (".png", ".svg"):
            fig.savefig(output.with_suffix(extension), dpi=350, bbox_inches="tight", pad_inches=.08)
        plt.close(fig)


def load_trial(trial):
    folder = SOURCE / trial
    meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))
    stimulus = meta["stimulus"]
    if stimulus["waveform"] != "ap_velocity_log_band_sweep":
        raise ValueError(f"{trial} must use the logarithmic visual velocity sweep")
    data = pd.read_csv(OUTPUT / f"{trial}.csv")
    response = estimate_response(data, stimulus)
    return stimulus, response


def save_trial(trial, stimulus, response, gain_limits=None):
    output = OUTPUT / f"{trial}_sweep_response"
    response.to_csv(output.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    plot_response(response, stimulus, output, gain_limits)
    return output.name


def plot_response_sheet(rows, direction, output, gain_limits=None):
    grouped = list(rows.groupby("band", sort=True))
    columns = max(band_rows.trial.nunique() for _, band_rows in grouped)
    bode = gain_limits is not None
    panels = 3 if bode else 1
    with plt.rc_context({
        "font.family": "Times New Roman", "font.size": 10,
        "xtick.direction": "in", "ytick.direction": "in", "axes.axisbelow": True,
        "svg.hashsalt": "ap-com-phase",
    }):
        fig, axes = plt.subplots(panels * len(grouped), columns, squeeze=False, sharey="row",
                                 figsize=(2.6 * columns, (4.1 if bode else 2.3) * len(grouped) + .7),
                                 layout="constrained")
        fig.suptitle(f"{direction.upper()} sweep · Visual stimulus velocity → AP COM velocity",
                     fontsize=15)
        fig.supxlabel("Frequency [Hz]")
        if not bode:
            fig.supylabel("Phase [deg]")
        for band_axes, (band, band_rows) in zip(np.split(axes, len(grouped)), grouped):
            trials = list(band_rows.groupby("trial", sort=False))
            lower, upper = band_rows.frequency_hz.agg(["min", "max"])
            ticks = MaxNLocator(nbins=4).tick_values(lower, upper)
            ticks = ticks[(ticks >= lower) & (ticks <= upper)]
            for trial_axes, (trial, response) in zip(band_axes.T, trials):
                _, subject, *_, number = trial.split("_")
                trial_axes[0].set_title(f"Band {band} · {subject} · {number}", fontsize=11)
                draw_phase(trial_axes[1 if bode else 0], response, marker_size=2.7)
                if bode:
                    gain, _, coherence = trial_axes
                    gain.plot(response.frequency_hz, response.gain_db, "o-", color="#176488", ms=2.7, lw=1)
                    gain.set_ylim(gain_limits)
                    gain.yaxis.set_major_locator(MaxNLocator(nbins=4))
                    coherence.plot(response.frequency_hz, response.local_coherence, "o-",
                                   color="#1f745a", ms=2.7, lw=1)
                    coherence.set(ylim=(-.04, 1.04), yticks=[0, .5, 1])
                for ax in trial_axes:
                    ax.set_xscale("log")
                    ax.set_xlim(lower * .98, upper * 1.02)
                    ax.set_xticks(ticks, labels=[f"{value:.3g}" for value in ticks])
                    ax.minorticks_off()
                    ax.grid(color="#d7dadd", linewidth=.45)
                    ax.tick_params(top=True, right=True, length=2.8, labelbottom=ax is trial_axes[-1])
            if bode:
                for ax, label in zip(band_axes[:, 0], ("Gain [dB]", "Phase [deg]", "Coherence")):
                    ax.set_ylabel(label)
            for ax in band_axes[:, len(trials):].flat:
                ax.set_visible(False)
        for extension in (".png", ".svg"):
            fig.savefig(output.with_suffix(extension), dpi=300, bbox_inches="tight", pad_inches=.08)
        plt.close(fig)


def export_response_sheets(bode=False):
    gain_limits = None
    if bode:
        summary = pd.read_csv(OUTPUT / "summary.csv")
        tables = []
        for trial in summary.loc[summary.group == "sweep", "trial"]:
            stimulus, response = load_trial(trial)
            if stimulus["band"] in (2, 3):
                tables.append(response.assign(trial=trial, band=stimulus["band"],
                                              direction=stimulus["direction"]))
        selected = pd.concat(tables, ignore_index=True)
        gain_limits = (5 * np.floor((selected.gain_db.min() - 1) / 5),
                       5 * np.ceil((selected.gain_db.max() + 1) / 5))
        identifiers = ["trial", "band", "direction"]
        selected[identifiers + selected.columns.drop(identifiers).tolist()].to_csv(
            OUTPUT / "sweep_bode_band2_3.csv", index=False, encoding="utf-8-sig"
        )
        name = "sweep_bode_band2_3"
        title = "Band 2・3のボード線図とコヒーレンス"
        description = """各試行は上からゲイン、位相、コヒーレンスです。
ゲインと位相は4周期のHann窓による推定で、ゲインの縦軸は全図共通です。
コヒーレンスは同じ窓内の4周期それぞれで求めた複素振幅から算出した局所推定値です。
単一スイープ中の近接周波数をまとめた指標で、4周期しかないため高めに出る場合があります。"""
        csv_link = '<p><a href="sweep_bode_band2_3.csv">全20試行の数値CSV</a></p>'
    else:
        source = pd.read_csv(OUTPUT / "sweep_response_all.csv")
        selected = source.loc[source.band.isin([2, 3])]
        name, title = "sweep_phase_band2_3", "Band 2・3の位相線図"
        description, csv_link = "", ""
    sections = []
    for direction in ("up", "down"):
        rows = selected.loc[selected.direction == direction]
        stem = f"{name}_{direction}"
        plot_response_sheet(rows, direction, OUTPUT / stem, gain_limits)
        sections.append(
            f'<section id="{direction}"><h2>{direction.upper()}（{rows.trial.nunique()}試行）</h2>'
            f'<p><a href="{stem}.png">PNG</a> ／ <a href="{stem}.svg">SVG</a></p>'
            f'<a href="{stem}.svg"><img src="{stem}.png" alt="{direction.upper()}の{title}"></a></section>'
        )
    (OUTPUT / f"{name}.html").write_text(f"""<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body{{font:15px/1.55 sans-serif;color:#233846;max-width:1700px;margin:20px auto;padding:0 16px}}
a{{color:#165b80}} h2{{margin:12px 0 0}} p{{margin:6px 0}} img{{display:block;width:100%;height:auto}}
section{{overflow-x:auto}} section img{{min-width:800px}}
</style>
<h1>{title}</h1>
<nav><a href="#up">UP</a> ／ <a href="#down">DOWN</a></nav>
<p>各画像は上段がBand 2、下段がBand 3です。列は被験者と試行番号で区別しています。</p>
<p>{description}</p>
{csv_link}
{''.join(sections)}
</html>
""", encoding="utf-8")


def export_all():
    summary = pd.read_csv(OUTPUT / "summary.csv")
    trials = summary.loc[summary.group == "sweep", "trial"]
    results = [(trial, *load_trial(trial)) for trial in trials]
    low = min(response.gain_db.min() for _, _, response in results)
    high = max(response.gain_db.max() for _, _, response in results)
    gain_limits = (5 * np.floor((low - 1) / 5), 5 * np.ceil((high + 1) / 5))
    cards = {}
    tables = []
    for trial, stimulus, response in results:
        output = save_trial(trial, stimulus, response, gain_limits)
        band = stimulus["band"]
        direction = stimulus["direction"]
        tables.append(response.assign(trial=trial, band=band, direction=direction))
        peak = response.loc[response.gain.idxmax()]
        label = "上昇" if direction == "up" else "下降"
        cards.setdefault(band, []).append(
            f'<figure><figcaption><strong>{escape(trial)}</strong><br>'
            f'{label} ／ {len(response)}点 ／ 最大ゲイン {peak.gain_db:.1f} dB '
            f'（{peak.frequency_hz:.3f} Hz）<br>'
            f'<a href="{output}.png">PNG</a> ／ <a href="{output}.svg">SVG</a> ／ '
            f'<a href="{output}.csv">CSV</a></figcaption>'
            f'<a href="{output}.svg"><img src="{output}.png" loading="lazy" '
            f'alt="{escape(trial)} のゲインと位相"></a></figure>'
        )
    combined = pd.concat(tables, ignore_index=True)
    identifiers = ["trial", "band", "direction"]
    combined[identifiers + combined.columns.drop(identifiers).tolist()].to_csv(
        OUTPUT / "sweep_response_all.csv", index=False, encoding="utf-8-sig"
    )
    nav = " ".join(f'<a href="#band-{band}">Band {band}</a>' for band in sorted(cards))
    sections = "\n".join(
        f'<section id="band-{band}"><h2>Band {band}（{len(cards[band])}試行）</h2>'
        f'<div class="grid">{"".join(cards[band])}</div></section>'
        for band in sorted(cards)
    )
    (OUTPUT / "sweep_response_all.html").write_text(f"""<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>スイープ刺激に対する前後COM速度の周波数応答</title>
<style>
body{{font:15px/1.55 sans-serif;color:#233846;max-width:1560px;margin:24px auto;padding:0 18px}}
a{{color:#165b80}} nav{{display:flex;gap:6px 20px;flex-wrap:wrap;position:sticky;top:0;
background:white;padding:12px 0;border-bottom:1px solid #dbe5eb;z-index:1}}
section{{scroll-margin-top:70px}} .grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}}
figure{{margin:0;border:1px solid #dbe5eb;padding:12px;min-width:0}}
figcaption{{overflow-wrap:anywhere}} img{{display:block;width:100%;height:auto}}
@media(max-width:900px){{.grid{{grid-template-columns:1fr}}}}
</style>
<p><a href="index.html">試行別レポート</a> ／ <a href="by_figure.html">図1〜4の一覧</a></p>
<h1>スイープ刺激に対する前後COM速度の周波数応答（{len(results)}試行）</h1>
<p>入力は前後の視覚刺激速度、出力は前後のCOM速度です。10〜95秒を4周期のHann窓で
1周期ずつ移動し、対数スイープの位相に同期する成分の複素振幅比を求めました。
ゲインの縦軸は全試行共通、位相は±180°表示です。灰色部は窓中心を置けない帯域端です。</p>
<nav aria-label="周波数帯">{nav} <a href="sweep_response_all.csv">全試行の数値CSV</a></nav>
{sections}
</html>
""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("trial", nargs="?")
    target.add_argument("--all", action="store_true", help="Export every sweep trial in summary.csv")
    target.add_argument("--phase-only", action="store_true", help="Group Band 2 and 3 phases by direction")
    target.add_argument("--bode", action="store_true", help="Group Band 2 and 3 Bode plots and coherence")
    args = parser.parse_args()
    if args.all:
        export_all()
    elif args.phase_only:
        export_response_sheets()
    elif args.bode:
        export_response_sheets(bode=True)
    else:
        save_trial(args.trial, *load_trial(args.trial))


if __name__ == "__main__":
    main()
