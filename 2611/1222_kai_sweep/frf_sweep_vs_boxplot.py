"""0.4 Hz・1周期窓のFRF箱ひげ図(予備① kai/otsubo, 周期間15点)に、予備②の0.2→0.4 Hz上昇スイープの
0.4 Hz区間(5周期)の1周期窓ゲイン・位相を重ねる。muraはスイープのデータがないので除く。

スイープ側: kai=1222の006-010、otsubo=1220の016-020。5試行の波形を平均してから、周期ごとに調和係数を求める
(1220_otsubo_sweep/frf_windows_04hz.py --window 1 と同じ処理)。箱は予備①(frf_windows_1cycle.csv)の0.4 Hz。
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OTSUBO = HERE.parent / "1220_otsubo_sweep"
sys.path.insert(0, str(OTSUBO))
import phase_windows as pw  # noqa: E402  (otsubo側のoverlayをoverlayとして読み込む)
from overlay import plt, RATE, SOURCE, source_file  # noqa: E402

spec = importlib.util.spec_from_file_location("kai_overlay", HERE / "overlay.py")
kai = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kai)
import overlay as otsubo  # noqa: E402

def sweep_cycles(mod, date, subject, trials, first_trial, FREQ):
    folder = SOURCE / f"{date}_{subject}_pilot_ap_0.2_0.4hz_sweep_20cm_s_5cycles_up_{first_trial:03}"
    stim = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]
    block, = [b for b in stim["frequency_blocks"] if b["frequency_hz"] == FREQ]
    time = np.arange(round(stim["duration_s"] * RATE) + 1) / RATE
    loaded = [mod.load_trial(SOURCE, t, time) for t in trials]
    v = np.mean([x[0] for x in loaded], axis=0)
    y = np.mean([x[1] for x in loaded], axis=0)
    u, yy = pw.cycle_coefficients(time, v, y, block).T
    h = yy / u
    return pd.DataFrame(dict(subject=subject, frequency_hz=FREQ, cycle=np.arange(1, len(h) + 1),
                             gain_ms=1000 * abs(h), phase_deg=np.angle(h, deg=True)))


def main():
    for freq in (0.2, 0.4):
        draw(freq)


def draw(FREQ):
    tag = f"{FREQ:.1f}hz"
    sweep = pd.concat([sweep_cycles(kai, "20261222", "kai", range(6, 11), 6, FREQ),
                       sweep_cycles(otsubo, "20261220", "otsubo", range(16, 21), 16, FREQ)], ignore_index=True)
    sweep.to_csv(HERE / f"frf_sweep_{tag}_1cycle_kai_otsubo.csv", index=False, float_format="%.9g", encoding="utf-8-sig")
    print(sweep.round(2).to_string(index=False))
    box = pd.read_csv(HERE.parent / "1220_mura_kai" / "frf_windows_1cycle.csv", encoding="utf-8-sig")
    box = box[box.frequency_hz == FREQ]
    subjects = ["kai", "otsubo"]
    labels = {"kai": "被験者2", "otsubo": "被験者3"}
    gain_max = 1.08 * max(box.gain_ms.max(), sweep.gain_ms.max())
    color, sw = "#176a78", "#e07b00"
    for metric, col in (("gain", "gain_ms"), ("phase", "phase_deg")):
        fig, ax = plt.subplots(figsize=(4.6, 4.2), layout="constrained")
        if metric == "phase":
            ax.axhline(0, color="#8491a0", linewidth=.8, zorder=1)
        vals = [box[box.subject == s][col].to_numpy() for s in subjects]
        ax.boxplot(vals, widths=.5, patch_artist=True, zorder=2,
                   boxprops=dict(facecolor="#d6e8eb", edgecolor=color), medianprops=dict(color=color, linewidth=1.8),
                   whiskerprops=dict(color=color), capprops=dict(color=color),
                   flierprops=dict(marker="o", markerfacecolor=color, markeredgecolor=color, markersize=4))
        rng = np.random.default_rng(0)
        for i, (v, s) in enumerate(zip(vals, subjects), 1):
            ax.plot(i + rng.uniform(-.12, .12, len(v)), v, "o", color=color, markersize=3.5, alpha=.55, zorder=3)
            d = sweep[sweep.subject == s]
            ax.plot(i + np.linspace(-.12, .12, len(d)), d[col], "D", color=sw, markeredgecolor="#7a4300",
                    markeredgewidth=.7, markersize=6.5, zorder=4)
        ax.plot([], [], "o", color=color, alpha=.55, markersize=3.5, label=f"予備①({FREQ} Hz定常)")
        ax.plot([], [], "D", color=sw, markeredgecolor="#7a4300", markersize=6.5, label=f"予備②スイープ({FREQ} Hz区間)")
        if metric == "phase":
            ax.set(ylabel="位相 [°]", ylim=(-190, 190), yticks=[-180, -90, 0, 90, 180])
        else:
            ax.set(ylabel="ゲイン [ms]", ylim=(0, gain_max))
        ax.set_xticks(range(1, 3), [labels[s] for s in subjects])
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), frameon=False, fontsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce3eb", linewidth=.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9eacb9")
        for ext in ("svg", "png"):
            fig.savefig(HERE / f"{metric}_boxplot_{tag}_1cycle_sweep_overlay.{ext}", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
