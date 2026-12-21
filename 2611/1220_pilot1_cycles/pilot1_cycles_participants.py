"""出力は逆推定した目標重心変位(1219の解析と同じ)。0.2 Hz 15周期の予備①を、参加者ごとに5試行平均してから1周期ずつFRFを推定する。

seguchi(実験者本人)は対象外。1周期ごとの推定(窓を伸ばさない)なので、
1周期目の過渡が後ろの周期の推定に混ざらない。
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "1219_target"))
sys.path.insert(0, str(HERE.parents[0] / "1211_seguchi_repeats"))
from pilot import CYCLES, FREQUENCY, RATE, SOURCE, fit_cycles, plt  # noqa: E402
from analyze_target_com import target_signal  # noqa: E402
sys.path.insert(0, str(HERE.parents[0] / "261130"))
from plot_grid_ap_com import read_signals, source_file  # noqa: E402
import pilot1_cycles  # noqa: E402
from pilot1_cycles import settling_table  # noqa: E402

# 元のdisplay_phaseは位相が-180°付近にある出力(推定COM)用。目標重心は0°付近なので
# 通常の(-180°, 180°]で表示する。
display_phase = pilot1_cycles.display_phase = lambda h: np.angle(h, deg=True)

PERIOD = 1 / FREQUENCY
DATE = "20261220"

def load(folder, name):
    # 既存のloadは参加者をseguchiに固定しているため、参加者名だけ変えて同じ処理を行う。
    meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))
    if meta["termination"] != "complete" or meta["participant"]["subject"] != name:
        raise ValueError(f"Unexpected trial: {folder.name}")
    return meta, read_signals(folder, meta)


REFERENCE_CYCLES = range(9, 16)   # 基準: 第9〜15周期をまとめた複素FRF
GAIN_TOL_PCT, PHASE_TOL_DEG = 20, 15   # 方法A: 暫定の固定許容幅
MIN_STEADY_CYCLES = 3             # 末尾まで最低3周期
RESAMPLES = 5000
PARTICIPANTS = {"kai": range(1, 6), "mura": range(1, 6), "otsubo": range(10, 15)}


def average_waveforms(name, trials):
    duration = CYCLES * PERIOD
    # 目標重心の逆推定のため刺激前後を含む格子で計算する。この5試行のCOM記録は
    # 約-5.0〜84.98 sで、1219の-8〜83秒より前側の余裕が短いため、-5〜84.9 sとした。
    time = np.arange(-5 * RATE, int(84.9 * RATE)) / RATE
    inputs, outputs = [], []
    for trial in trials:
        folder, = SOURCE.glob(f"{DATE}_{name}_pilot_ap_single_sine_20cm_s_0.2hz_15cycles_{trial:03}")
        meta, (ct, com, qt, velocity, *_) = load(folder, name)
        if meta["participant"]["trial_number"] != trial:
            raise ValueError(f"trial number mismatch: {folder.name}")
        if max(np.diff(qt).max(), np.diff(ct).max()) > .05 or qt[-1] < duration or ct[0] > 0 or ct[-1] < duration:
            raise ValueError(f"Incomplete synchronized signals: {folder.name}")
        inputs.append(np.interp(time, qt, velocity, left=0))
        outputs.append(target_signal(meta, time, ct, com))
    return time, np.array(inputs), np.array(outputs)


def plot_cycles(out, name, n_trials, time, target, cycles):
    fig, (wave, gain, phase) = plt.subplots(3, 1, figsize=(10.5, 7.6), layout="constrained",
                                           gridspec_kw={"height_ratios": [1.35, 1, 1]})
    fig.suptitle(f"0.2 Hz　{name}　{n_trials}試行平均の目標重心変位から1周期ずつFRFを推定", fontsize=15)
    blue = "#185985"
    wave.plot(time, 1000 * (target - target.mean()), color=blue, lw=1.1)
    wave.set(title="刺激開始でそろえた平均波形(逆推定した目標重心)", ylabel="前後の目標重心変位 [mm]",
             xlabel="刺激開始からの時間 [s]", xlim=(0, CYCLES * PERIOD), xticks=np.arange(CYCLES + 1) * PERIOD)
    gain.plot(cycles.cycle, cycles.gain_ms, "o-", color=blue, ms=5)
    gain.set(title="視覚速度→目標重心変位のゲインと位相を1周期ずつ推定", ylabel="ゲイン [ms]", ylim=(0, None))
    phase.plot(cycles.cycle, cycles.phase_deg, "o-", color=blue, ms=5)
    phase.set(ylabel="位相 [°]", xlabel="刺激開始からの周期番号")
    for ax in (gain, phase):
        ax.set(xlim=(.5, CYCLES + .5), xticks=cycles.cycle)
    for ax in (wave, gain, phase):
        ax.set_axisbelow(True)
        ax.grid(alpha=.22)
    fig.savefig(out / "cycles.png", dpi=165)
    plt.close(fig)


def first_steady(passed):
    """全周期のうち、そこから末尾まで全て合格する最小の周期番号。なければNone。"""
    for k in range(1, CYCLES - MIN_STEADY_CYCLES + 2):
        if passed[k - 1:].all():
            return k
    return None


def judge(coef, rng):
    """coef: (試行, 周期, [入力, 出力]) の複素係数。最小二乗は線形なので、試行平均の波形の
    係数は試行ごとの係数の平均に等しい。"""
    ref = np.array(REFERENCE_CYCLES) - 1

    def frf(c):
        u, y = c[..., 0], c[..., 1]
        h = y * u.conj() / abs(u) ** 2
        h_ref = (y[..., ref] * u[..., ref].conj()).sum(-1) / (abs(u[..., ref]) ** 2).sum(-1)
        return h, h_ref

    h, h_ref = frf(coef.mean(0))
    ratio = h / h_ref
    gain_diff_pct = 100 * (abs(ratio) - 1)
    phase_diff_deg = np.angle(ratio, deg=True)
    fixed_pass = (abs(gain_diff_pct) <= GAIN_TOL_PCT) & (abs(phase_diff_deg) <= PHASE_TOL_DEG)

    # 方法B: 試行を復元抽出して平均波形を作り直し、周期ごとの「基準との差」の不確かさを求める。
    idx = rng.integers(0, len(coef), (RESAMPLES, len(coef)))
    hb, hb_ref = frf(coef[idx].mean(1))
    diff = h - h_ref
    diff_b = hb - hb_ref[:, None]
    radius = np.quantile(abs(diff_b - diff), .95, axis=0)
    boot_pass = abs(diff) <= radius
    gain_lo, gain_hi = np.quantile(abs(hb), [.025, .975], axis=0)
    phase_b = np.angle(h) + np.angle(hb / h, deg=False)
    phase_lo, phase_hi = np.degrees(np.quantile(np.angle(hb / h), [.025, .975], axis=0))
    return dict(h=h, h_ref=h_ref, gain_diff_pct=gain_diff_pct, phase_diff_deg=phase_diff_deg,
                fixed_pass=fixed_pass, dist=abs(diff), radius=radius, boot_pass=boot_pass,
                gain_lo=gain_lo, gain_hi=gain_hi, phase_lo=phase_lo, phase_hi=phase_hi)


def plot_judgement(results):
    names = list(results)
    fig, axes = plt.subplots(3, len(names), figsize=(4.6 * len(names), 8.6), sharex=True,
                             layout="constrained", squeeze=False)
    fig.suptitle("定常到達周期の判定(基準=第9〜15周期のFRF)　上: ゲイン　中: 位相　下: 基準との差", fontsize=13)
    blue, green, orange = "#185985", "#6fae8a", "#d9822b"
    for col, name in enumerate(names):
        r = results[name]
        gain, phase, dist = axes[:, col]
        h, ref = r["h"], r["h_ref"]
        cyc = np.arange(1, CYCLES + 1)
        g0, p0 = 1000 * abs(ref), np.degrees(np.angle(ref))
        gain.axhspan(g0 * (1 - GAIN_TOL_PCT / 100), g0 * (1 + GAIN_TOL_PCT / 100), color=green, alpha=.25,
                     label="A: 固定許容幅")
        gain.axhline(g0, color="#426252", lw=1, ls="--", label="基準")
        gain.errorbar(cyc, 1000 * abs(h), yerr=[1000 * (abs(h) - r["gain_lo"]), 1000 * (r["gain_hi"] - abs(h))],
                      fmt="o-", color=blue, ms=4, capsize=2, lw=1, label="各周期とB: 試行ブートストラップ95%")
        phase.axhspan(p0 - PHASE_TOL_DEG, p0 + PHASE_TOL_DEG, color=green, alpha=.25)
        phase.axhline(p0, color="#426252", lw=1, ls="--")
        ph = np.degrees(np.angle(h))
        phase.errorbar(cyc, ph, yerr=[np.maximum(0, ph - (ph + r["phase_lo"])), np.maximum(0, r["phase_hi"])],
                       fmt="o-", color=blue, ms=4, capsize=2, lw=1)
        dist.bar(cyc - .2, 1000 * r["dist"], width=.4, color=np.where(r["boot_pass"], blue, "#b44"), label="基準との距離")
        dist.plot(cyc + .2, 1000 * r["radius"], "_", color=orange, ms=10, mew=2, label="B: 95%半径(これ以下なら合格)")
        for ax, k, label in ((gain, r["k_fixed"], "A"), (dist, r["k_boot"], "B")):
            if k:
                ax.axvline(k - .5, color=orange if label == "B" else "#2a7", lw=1.4)
        gain.set(title=f"{name}　A: " + (f"第{r['k_fixed']}周期" if r["k_fixed"] else "なし")
                 + "　B: " + (f"第{r['k_boot']}周期" if r["k_boot"] else "なし"), ylabel="ゲイン [ms]", ylim=(0, None))
        phase.set(ylabel="位相 [°]")
        dist.set(ylabel="|H − 基準| [ms]", xlabel="刺激開始からの周期番号", xticks=cyc)
        for ax in (gain, phase, dist):
            ax.grid(alpha=.22)
            ax.set_axisbelow(True)
    axes[0, 0].legend(frameon=False, fontsize=7)
    axes[2, 0].legend(frameon=False, fontsize=7)
    fig.savefig(HERE / "judgement.png", dpi=165)
    plt.close(fig)


def plot_cycle_svg(path, cycles):
    """題目なし。ゲイン・位相・試行間コヒーレンスを1周期窓で並べる。"""
    color = "#176a78"
    fig, (gain, phase, coh) = plt.subplots(3, 1, sharex=True, figsize=(5.6, 6.2), layout="constrained")
    gain.plot(cycles.cycle, cycles.gain_ms, "o-", color=color, linewidth=1.6, markersize=5)
    gain.set(ylabel="ゲイン [ms]", ylim=(0, None))
    phase.axhline(0, color="#8491a0", linewidth=.8, zorder=1)
    phase.plot(cycles.cycle, cycles.phase_deg, "o-", color=color, linewidth=1.2, markersize=5)
    phase.set(ylabel="位相 [°]", ylim=(-190, 190), yticks=[-180, -90, 0, 90, 180])
    coh.plot(cycles.cycle, cycles.coherence_across_trials, "o-", color=color, linewidth=1.6, markersize=5)
    coh.set(ylabel="試行間コヒーレンス γ²", ylim=(-.025, 1.025), yticks=np.linspace(0, 1, 5),
            xlabel="刺激開始からの周期番号(1周期窓)", xticks=cycles.cycle, xlim=(.5, CYCLES + .5))
    for ax in (gain, phase, coh):
        ax.set_axisbelow(True)
        ax.grid(color="#dce3eb", linewidth=.65)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path)
    plt.close(fig)


def main():
    results, judged = {}, {}
    for name, trials in PARTICIPANTS.items():
        out = HERE / name
        out.mkdir(exist_ok=True)
        time, inputs, outputs = average_waveforms(name, trials)
        visual, target = inputs.mean(0), outputs.mean(0)
        coef = np.array([fit_cycles(time, i, o) for i, o in zip(inputs, outputs)])
        u, y = fit_cycles(time, visual, target).T
        assert np.allclose(coef.mean(0), np.column_stack([u, y]), rtol=1e-6, atol=1e-12)
        h = y * u.conj() / abs(u) ** 2
        cycle = np.arange(1, CYCLES + 1)
        cycles = pd.DataFrame(dict(cycle=cycle, start_s=(cycle - 1) * PERIOD, end_s=cycle * PERIOD,
                                   gain_ms=1000 * abs(h), phase_deg=display_phase(h),
                                   real_ms=1000 * h.real, imag_ms=1000 * h.imag))
        # 1周期窓だと「窓内の周期間」のコヒーレンスは定義上いつも1になる。代わりに、同じ周期の
        # 試行間(5試行)で |ΣYU*|²/(Σ|U|²Σ|Y|²) を計算する(試行間の一致度)。
        cu, cy = coef[..., 0], coef[..., 1]
        cycles["coherence_across_trials"] = (abs((cy * cu.conj()).mean(0)) ** 2
                                             / ((abs(cu) ** 2).mean(0) * (abs(cy) ** 2).mean(0)))
        cycles.to_csv(out / "cycle_frf.csv", index=False, float_format="%.9g", encoding="utf-8-sig")
        settling_table(y * u.conj(), abs(u) ** 2).to_csv(out / "settling.csv", index=False,
                                                         float_format="%.9g", encoding="utf-8-sig")
        use = (time >= 0) & (time < CYCLES * PERIOD)
        plot_cycles(out, name, len(trials), time[use], target[use], cycles)
        results[name] = cycles
        plot_cycle_svg(out / f"cycle_frf_{name}.svg", cycles)
        j = judge(coef, np.random.default_rng(20261221))
        j["k_fixed"], j["k_boot"] = first_steady(j["fixed_pass"]), first_steady(j["boot_pass"])
        judged[name] = j
        pd.DataFrame(dict(cycle=cycle, gain_ms=1000 * abs(j["h"]), phase_deg=np.degrees(np.angle(j["h"])),
                          gain_diff_pct=j["gain_diff_pct"], phase_diff_deg=j["phase_diff_deg"],
                          fixed_pass=j["fixed_pass"], dist_ms=1000 * j["dist"],
                          boot_radius_ms=1000 * j["radius"], boot_pass=j["boot_pass"],
                          gain_lo95_ms=1000 * j["gain_lo"], gain_hi95_ms=1000 * j["gain_hi"])
                     ).to_csv(out / "judgement.csv", index=False, float_format="%.6g", encoding="utf-8-sig")
        print(name, "trials", list(trials))
        print(cycles[["cycle", "gain_ms", "phase_deg", "coherence_across_trials"]].round(2).to_string(index=False))

    plot_judgement(judged)
    summary = pd.DataFrame([dict(participant=n, trials=len(PARTICIPANTS[n]),
                                 reference_gain_ms=1000 * abs(j["h_ref"]),
                                 reference_phase_deg=np.degrees(np.angle(j["h_ref"])),
                                 first_steady_cycle_A_fixed=j["k_fixed"], first_steady_cycle_B_bootstrap=j["k_boot"],
                                 A_pass_cycles=int(j["fixed_pass"].sum()), B_pass_cycles=int(j["boot_pass"].sum()))
                            for n, j in judged.items()])
    summary.to_csv(HERE / "judgement_summary.csv", index=False, float_format="%.6g", encoding="utf-8-sig")
    print(summary.to_string(index=False))

    fig, (gain, phase) = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True, layout="constrained")
    fig.suptitle("0.2 Hz　視覚速度→目標重心変位　5試行平均から1周期ずつ推定したFRF", fontsize=14)
    for name, cycles in results.items():
        gain.plot(cycles.cycle, cycles.gain_ms, "o-", ms=4, label=name)
        phase.plot(cycles.cycle, cycles.phase_deg, "o-", ms=4, label=name)
    gain.set(ylabel="ゲイン [ms]", ylim=(0, None))
    phase.set(ylabel="位相 [°]", xlabel="刺激開始からの周期番号", xticks=range(1, CYCLES + 1))
    gain.legend(frameon=False)
    for ax in (gain, phase):
        ax.grid(alpha=.22)
        ax.set_axisbelow(True)
    fig.savefig(HERE / "cycles_all.png", dpi=165)


if __name__ == "__main__":
    main()
