"""Export a publication-style time history or browse all processed AP COM figures."""

import argparse
from html import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
import pandas as pd

from plot_grid_ap_com import OUTPUT, ROOMS


FIGURE_TITLES = (
    "時刻歴",
    "視覚刺激速度とCOM変位差",
    "視覚刺激速度とCOM速度",
    "視覚刺激加速度とCOM加速度",
)


def plot_time_history(stem, data, interval):
    style = {
        "font.family": "Times New Roman",
        "font.size": 10,
        "mathtext.fontset": "stix",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "axes.linewidth": 1.0,
        "axes.axisbelow": True,
        "svg.fonttype": "path",
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(5.85, 4.65),
                                 gridspec_kw={"hspace": .08})
        panels = (
            ("vr_ap_m_s", "Visual stimulus\nvelocity [mm/s]", "#176488"),
            ("com_ap_minus_baseline_m", "COM displacement\nfrom baseline [mm]", "#a05223"),
            ("com_ap_velocity_m_s", "COM velocity [mm/s]", "#1f745a"),
        )
        for ax, letter, (column, label, color) in zip(axes, "abc", panels):
            ax.axvspan(interval.start_s, interval.end_s, color="#e3f0e9", lw=0, zorder=0)
            ax.axvline(0, color="#657077", lw=.6)
            ax.plot(data.t_s, data[column] * 1000, color=color, lw=.7)
            ax.set(ylabel=label)
            ax.text(.008, .95, f"({letter})", transform=ax.transAxes, va="top", fontweight="bold", fontsize=9)
            ax.grid(color="#d7dadd", linewidth=.45)
            ax.tick_params(top=True, right=True, length=3)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axes[1].yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        axes[-1].set(xlabel="Time from stimulus onset [s]",
                     xlim=(-4.25, data.t_s.iloc[-1]))
        axes[-1].xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
        fig.align_ylabels(axes)
        for extension in ("svg", "png"):
            fig.savefig(stem.with_suffix(f".{extension}"), bbox_inches="tight", pad_inches=.05, dpi=600)
        plt.close(fig)


def plot_scatter(path, data, row, quantity):
    if quantity == "displacement":
        unit, scale, display_unit = "m_s", 1000, "mm/s"
        response, response_unit = "COM displacement from baseline", "mm"
        y_column = "com_ap_minus_baseline_m"
        conditions = (("", f"vr_ap_{unit}", ""),)
    else:
        if quantity == "velocity":
            unit, scale, display_unit = "m_s", 1000, "mm/s"
            response, y_column = "COM velocity", "com_ap_velocity_m_s"
        else:
            unit, scale, display_unit = "m_s2", 1, "m/s²"
            response, y_column = "COM acceleration (centered)", "com_ap_acceleration_centered_m_s2"
        response_unit = display_unit
        conditions = (
            ("zero", f"vr_ap_{unit}", "Same time"),
            ("pd", f"vr_ap_at_t_minus_td_{unit}", f"Stimulus shifted by {row.delay_s:g} s"),
        )

    points = data.loc[data[f"{quantity}_scatter"]]
    y = points[y_column] * scale
    fig, axes = plt.subplots(1, len(conditions), squeeze=False, sharex=True, sharey=True,
                             figsize=(7.5, 3.55), layout="constrained")
    for ax, (suffix, column, title) in zip(axes[0], conditions):
        x = points[column] * scale
        scatter = ax.scatter(x, y, c=points.t_s, vmin=row.start_s, vmax=row.end_s,
                             cmap="viridis", s=4, alpha=.48, linewidths=0)
        if suffix:
            prefix = "acceleration_" if quantity == "acceleration" else ""
            slope = row[f"{prefix}slope_{suffix}"]
            intercept = row[f"{prefix}intercept_{suffix}_{unit}"]
            r2 = row[f"{prefix}r2_{suffix}"]
            limits = np.array([x.min(), x.max()])
            ax.plot(limits, slope * limits + intercept * scale, color="#b73a27", lw=1.3)
            ax.set_title(f"{title}\nSlope {slope:+.4f}    R² {r2:.3f}", fontsize=10)
        stimulus = "acceleration" if quantity == "acceleration" else "velocity"
        ax.set_xlabel(f"Visual stimulus {stimulus} [{display_unit}]")
        ax.grid(alpha=.25)
    axes[0, 0].set_ylabel(f"{response} [{response_unit}]")
    fig.colorbar(scatter, ax=list(axes[0]), label="Response time [s]")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def export_gallery(summary):
    assets = OUTPUT / "by_figure"
    assets.mkdir(exist_ok=True)
    cards = [[] for _ in FIGURE_TITLES]
    for trial, row in summary.iterrows():
        data = pd.read_csv(OUTPUT / f"{trial}.csv")
        plot_time_history(assets / f"{trial}_1", data, row)
        for number, quantity in enumerate(("displacement", "velocity", "acceleration"), 2):
            plot_scatter(assets / f"{trial}_{number}.png", data, row, quantity)
        for number, section in enumerate(cards, 1):
            stem = f"by_figure/{escape(trial)}_{number}"
            svg_link = f' ／ <a href="{stem}.svg">SVG</a>' if number == 1 else ""
            section.append(
                f'<figure><figcaption><strong>{escape(trial)}</strong><br>'
                f'{ROOMS[row.room]} ／ 静止基準 {escape(row.rest_reference)}'
                f' ／ <a href="{stem}.png">PNG</a>{svg_link}</figcaption>'
                f'<a href="{stem}.png"><img src="{stem}.png" loading="lazy" '
                f'alt="{escape(trial)} の図{number}"></a></figure>'
            )

    navigation = " ".join(f'<a href="#figure-{i}">図{i} {title}</a>'
                          for i, title in enumerate(FIGURE_TITLES, 1))
    sections = "\n".join(
        f'<section id="figure-{i}"><h2>図{i} {title}（{len(group)}試行）</h2>'
        f'<div class="grid">{"".join(group)}</div></section>'
        for i, (title, group) in enumerate(zip(FIGURE_TITLES, cards), 1)
    )
    (OUTPUT / "by_figure.html").write_text(f"""<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>前後刺激とCOMの図別一覧</title>
<style>
body{{font:15px/1.55 sans-serif;color:#233846;max-width:1560px;margin:24px auto;padding:0 18px}}
a{{color:#165b80}} nav{{display:flex;flex-wrap:wrap;gap:6px 20px;position:sticky;top:0;
background:white;padding:12px 0;border-bottom:1px solid #dbe5eb;z-index:1}}
section{{scroll-margin-top:100px}} .grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}}
main:has(section:target) section:not(:target){{display:none}}
figure{{margin:0;border:1px solid #dbe5eb;padding:12px;min-width:0}}
figcaption{{overflow-wrap:anywhere}} img{{display:block;width:100%;height:auto}}
@media(max-width:900px){{.grid{{grid-template-columns:1fr}}}}
</style>
<p><a href="index.html">試行別レポート</a></p>
<h1>前後刺激とCOMの図別一覧</h1>
<p>図1の緑の範囲は散布図の解析区間です。図3・4は左が同時刻、右が遅延補正後です。</p>
<nav aria-label="図番号"><a href="by_figure.html">すべて</a> {navigation}</nav>
<main>{sections}</main>
</html>
""", encoding="utf-8")
    index = OUTPUT / "index.html"
    link = '<p><a href="by_figure.html">図1〜4を全試行で見る</a></p>'
    original = index.read_text(encoding="utf-8")
    if link not in original:
        index.write_text(original.replace('<p><a href="summary.csv">', link + '\n<p><a href="summary.csv">', 1),
                         encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("trial", nargs="?", help="Trial name as listed in the analysis summary")
    target.add_argument("--all", action="store_true", help="Export figures 1–4 for every trial")
    args = parser.parse_args()
    summary = pd.read_csv(OUTPUT / "summary.csv", index_col="trial")
    if args.all:
        export_gallery(summary)
    else:
        source = OUTPUT / f"{args.trial}.csv"
        stem = source.with_name(f"{source.stem}_time_histories_en")
        plot_time_history(stem, pd.read_csv(source), summary.loc[args.trial])


if __name__ == "__main__":
    main()
