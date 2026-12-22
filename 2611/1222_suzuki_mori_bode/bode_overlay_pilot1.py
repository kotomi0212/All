"""mura・kai・otsubo(0.2/0.4 Hz 単一正弦15周期×5試行, 12/20)を、suzuki_ta・mori(0.1->0.5 Hz上昇スイープ, 8試行)のボード線図に重ねる。

どちらも刺激速度20 cm/s、ゲイン=目標COM変位/刺激速度[ms]、1周期窓のH1。点=周期の平均(位相は円平均)、ひげ=周期の最小〜最大。
(mura/kai/otsubo は15周期、suzuki_ta/mori は5周期。周期数・試行数・刺激形式が異なる点に注意)
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
HERE = Path(__file__).resolve().parent
sweep = pd.read_csv(HERE / "frf_1cycle_8trials.csv", encoding="utf-8-sig")
pilot = pd.read_csv(HERE.parent / "1220_mura_kai" / "frf_windows_1cycle.csv", encoding="utf-8-sig")
COL = {"suzuki_ta": "#176a78", "mori": "#d44c17", "mura": "#8a8a8a", "kai": "#b89a2a", "otsubo": "#7b5ea7"}
MK = {"suzuki_ta": "o", "mori": "o", "mura": "s", "kai": "^", "otsubo": "D"}
OFF = {k: 0 for k in COL}  # 周波数の真上に描く(重なりは許容)


def stats(v, phase):
    if phase:
        m = np.degrees(np.angle(np.exp(1j * np.radians(v)).mean())); w = m + (v - m + 180) % 360 - 180
        return m, m - w.min(), w.max() - m
    return v.mean(), v.mean() - v.min(), v.max() - v.mean()


def draw(subjects, name, steady_only=False):
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 7), sharex=True, layout="constrained")
    summary = []
    for s in subjects:
        d = sweep[sweep.subject == s].rename(columns={"cycle": "c"}) if s in ("suzuki_ta", "mori") else pilot[pilot.subject == s].rename(columns={"center_cycle": "c"})
        if steady_only and s not in ("suzuki_ta", "mori"): d = d[d.c >= 6]
        for ax, col, ph in zip(axes, ("gain_ms", "phase_deg"), (False, True)):
            xs, ms, lo, hi = [], [], [], []
            for f, g in d.groupby("frequency_hz"):
                m, l, h = stats(g[col].to_numpy(), ph); xs.append(f * 10 ** OFF[s]); ms.append(m); lo.append(l); hi.append(h)
                summary.append(dict(subject=s, frequency_hz=f, quantity=col, value=round(m, 2)))
            big = s in ("suzuki_ta", "mori")
            ax.errorbar(xs, ms, yerr=[lo, hi], fmt=MK[s] + ("-" if big else ":"), color=COL[s], capsize=3, lw=1.6 if big else 1.0,
                        ms=6 if big else 5, alpha=1 if big else .85, zorder=3 if big else 2, label=s)
    for ax in axes:
        ax.set_xscale("log"); ax.grid(color="#dce3eb", lw=.65, which="both"); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, None); axes[0].set_ylabel("ゲイン（目標重心変位／刺激速度）[ms]")
    axes[1].set_ylabel("位相 [°]"); axes[1].axhline(0, color="#8491a0", lw=.8); axes[1].set_ylim(-190, 190); axes[1].set_yticks([-180, -90, 0, 90, 180])
    axes[1].set_xticks([.1, .2, .3, .4, .5], ["0.1", "0.2", "0.3", "0.4", "0.5"]); axes[1].minorticks_off(); axes[1].set_xlabel("周波数 [Hz]")
    axes[1].set_xlim(.085, .6); axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(HERE / f"{name}.png", dpi=150); plt.close(fig)
    return pd.DataFrame(summary)


all_cycles = draw(list(COL), "bode_overlay_pilot1")
draw(list(COL), "bode_overlay_pilot1_steady", steady_only=True)
print(all_cycles.pivot_table(index=["quantity", "frequency_hz"], columns="subject", values="value").to_string())
