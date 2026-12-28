"""スライド15・20・24用: 目標重心変位ではなく COP(AP) を出力として再計算した、振幅のブートストラップと1周期窓FRF。

出力(入力は視覚刺激速度[m/s]、出力は COP(AP)[m]。2 Hz LPF・刺激前 -3〜-1 s でゼロ点補正は cop_slides.py と同じ):
  - bootstrap_amplitude_trials (元: 1220_mura_kai/bootstrap_amplitude_trials.py)  → スライド15
  - cycle_frf_{subject}_{f}hz (元: pilot1_cycles_participants.plot_cycle_svg / frf_1cycle_04hz.py) → スライド20・24
  - {gain,phase}_boxplot_{f}hz_1cycle_first_red (元: frf_boxplot_1cycle.py --first-red) → スライド20
解析手順(周期ごとの定数+トレンド+sin+cos当てはめ、5試行平均、試行間コヒーレンス、ブートストラップ10000回・seed 20261224)は元と同じ。
ゲイン[ms]=|COP[m]/視覚速度[m/s]|×1000。
"""
import sys

import numpy as np
import pandas as pd

from cop_slides import OUT, SINE_TRIALS, SINE_CYCLES, RATE, plt, sine

sys.path.insert(0, str(OUT.parents[2] / "2611" / "261130"))
from analyze_1208_com import fit  # noqa: E402

SUBJECTS = ("mura", "kai", "otsubo")
COLOR = "#176a78"
DRAWS, SEED = 10_000, 20261224


def data():
    out = {}
    for s in SUBJECTS:
        for f in (.2, .4):
            t, w = sine(s, f)
            out[s, f] = t, w[:, 1], w[:, 2] / 1000  # time, 速度[m/s](試行,N), COP[m]
    return out


def per_trial_amplitude(t, vel, cop, f):
    z = []
    for v, y in zip(vel, cop):
        (u, yy), _, r2, _ = fit(t, v, y, f)
        assert np.isclose(abs(u), .2, rtol=.005) and r2[0] >= .999
        z.append(yy * np.conj(u) / abs(u))
    return np.array(z)


def bootstrap_amplitude(d):
    rng = np.random.default_rng(SEED)
    rows = []
    # 元スクリプトと同じ順(mura,kai の0.2/0.4 → otsubo)で乱数を消費
    for s, f in [(s, f) for s in ("mura", "kai") for f in (.2, .4)] + [("otsubo", .2), ("otsubo", .4)]:
        t, vel, cop = d[s, f]
        z = per_trial_amplitude(t, vel, cop, f)
        total = len(z)
        for n in range(1, total + 1):
            weights = rng.multinomial(n, np.ones(total) / total, DRAWS) / n
            amp = 1000 * abs(weights @ z)
            rows.append([s, f, n, amp.mean(), *np.percentile(amp, [50, 5, 95, 2.5, 97.5])])
    table = pd.DataFrame(rows, columns=["subject", "Hz", "n", "mean_mm", "median_mm", "lo90_mm", "hi90_mm", "lo95_mm", "hi95_mm"])
    (OUT / "frf").mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "frf" / "bootstrap_amplitude_trials_cop.csv", index=False, float_format="%.9g", encoding="utf-8-sig")
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), layout="constrained")
    for r, f in enumerate((.2, .4)):
        for c, s in enumerate(SUBJECTS):
            ax, dd = axes[r, c], table[(table.subject == s) & (table.Hz == f)]
            ax.vlines(dd.n, dd.lo95_mm, dd.hi95_mm, color="#102e48", linewidth=1.6, label="95%区間")
            ax.vlines(dd.n, dd.lo90_mm, dd.hi90_mm, color="#6bbfb0", linewidth=6, label="90%区間")
            ax.scatter(dd.n, dd.mean_mm, color="#102e48", s=18, zorder=4, label="平均")
            ax.scatter(dd.n, dd.median_mm, marker="_", color="#d44c17", s=110, zorder=5, label="中央値")
            ax.set(title=f"被験者{c + 1}  {f:g} Hz", xticks=range(1, 6), ylim=(0, 1.08 * dd.hi95_mm.max()))
            if r == 1:
                ax.set_xlabel("抽出試行数")
            if c == 0:
                ax.set_ylabel("COP前後変位の片振幅 [mm]")
            ax.grid(alpha=.25)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=4)
    fig.savefig(OUT / "frf" / "bootstrap_amplitude_trials_cop.svg")
    fig.savefig(OUT / "frf" / "bootstrap_amplitude_trials_cop.png", dpi=170)
    plt.close(fig)
    print(table[table.n.isin([1, 5])].round(2).to_string(index=False))


def cycle_table(t, vel, cop, f):
    samples = round(RATE / f)
    coef = np.array([[fit(t[c * samples:(c + 1) * samples], v[c * samples:(c + 1) * samples],
                          y[c * samples:(c + 1) * samples], f)[0] for c in range(SINE_CYCLES)]
                     for v, y in zip(vel, cop)])  # (試行, 周期, [U, Y])
    cu, cy = coef[..., 0], coef[..., 1]
    assert np.allclose(abs(cu), .2, rtol=.005)
    u, y = cu.mean(0), cy.mean(0)  # 5試行平均波形の係数(最小二乗は線形)
    h = y * u.conj() / abs(u) ** 2
    cycle = np.arange(1, SINE_CYCLES + 1)
    return pd.DataFrame(dict(cycle=cycle, gain_ms=1000 * abs(h), phase_deg=np.angle(h, deg=True),
                             coherence_across_trials=abs((cy * cu.conj()).mean(0)) ** 2
                             / ((abs(cu) ** 2).mean(0) * (abs(cy) ** 2).mean(0))))


def cycle_figure(tab, f, name):
    fig, (gain, phase, coh) = plt.subplots(3, 1, sharex=True, figsize=(5.6, 6.2), layout="constrained")
    gain.plot(tab.cycle, tab.gain_ms, "o-", color=COLOR, linewidth=1.6, markersize=5)
    gain.set(ylabel="ゲイン [ms]", ylim=(0, None))
    phase.axhline(0, color="#8491a0", linewidth=.8, zorder=1)
    phase.plot(tab.cycle, tab.phase_deg, "o-", color=COLOR, linewidth=1.2, markersize=5)
    phase.set(ylabel="位相 [°]", ylim=(-190, 190), yticks=[-180, -90, 0, 90, 180])
    coh.plot(tab.cycle, tab.coherence_across_trials, "o-", color=COLOR, linewidth=1.6, markersize=5)
    coh.set(ylabel="試行間コヒーレンス γ²", ylim=(-.025, 1.025), yticks=np.linspace(0, 1, 5),
            xlabel="刺激開始からの周期番号(1周期窓" + ("、0.4 Hz)" if f == .4 else ")"),
            xticks=tab.cycle, xlim=(.5, SINE_CYCLES + .5))
    for ax in (gain, phase, coh):
        ax.set_axisbelow(True)
        ax.grid(color="#dce3eb", linewidth=.65)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "frf" / f"{name}.svg")
    fig.savefig(OUT / "frf" / f"{name}.png", dpi=160)
    plt.close(fig)


def boxplot(tabs, metric, f, gain_max):
    fig, ax = plt.subplots(figsize=(4.6, 4.2), layout="constrained")
    col = "gain_ms" if metric == "gain" else "phase_deg"
    values = [tabs[s, f][col].to_numpy() for s in SUBJECTS]
    if metric == "phase":
        ax.axhline(0, color="#8491a0", linewidth=.8, zorder=1)
    ax.boxplot(values, widths=.5, showmeans=False, patch_artist=True, zorder=2,
               boxprops=dict(facecolor="#d6e8eb", edgecolor=COLOR), medianprops=dict(color=COLOR, linewidth=1.8),
               whiskerprops=dict(color=COLOR), capprops=dict(color=COLOR),
               flierprops=dict(marker="o", markerfacecolor=COLOR, markeredgecolor=COLOR, markersize=4))
    rng = np.random.default_rng(0)
    for i, v in enumerate(values, 1):
        jitter = rng.uniform(-.12, .12, len(v))
        ax.plot(i + jitter, v, "o", color=COLOR, markersize=3.5, alpha=.55, zorder=3)
        ax.plot((i + jitter)[:1], v[:1], "o", color="#d62728", markersize=6.5, zorder=4)  # 第1周期
    if metric == "phase":
        ax.set(ylabel="位相 [°]", ylim=(-190, 190), yticks=[-180, -90, 0, 90, 180])
    else:
        ax.set(ylabel="ゲイン [ms]", ylim=(0, gain_max))
    ax.set_xticks(range(1, 4), [f"被験者{i}" for i in (1, 2, 3)])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce3eb", linewidth=.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9eacb9")
    name = f"{metric}_boxplot_{f:.1f}hz_1cycle_first_red"
    fig.savefig(OUT / "frf" / f"{name}.svg")
    fig.savefig(OUT / "frf" / f"{name}.png", dpi=160)
    plt.close(fig)


def main():
    d = data()
    bootstrap_amplitude(d)
    tabs = {}
    for (s, f), (t, vel, cop) in d.items():
        tabs[s, f] = cycle_table(t, vel, cop, f)
        tabs[s, f].to_csv(OUT / "frf" / f"cycle_frf_{s}_{f:.1f}hz.csv", index=False, float_format="%.9g", encoding="utf-8-sig")
        cycle_figure(tabs[s, f], f, f"cycle_frf_{s}_{f:.1f}hz")
    gain_max = 1.08 * max(tab.gain_ms.max() for tab in tabs.values())
    for f in (.2, .4):
        for metric in ("gain", "phase"):
            boxplot(tabs, metric, f, gain_max)


if __name__ == "__main__":
    main()
