"""フィットしたモデルが目標重心変位の時間波形をどれだけ再現するかを調べる。

入力: 刺激速度 u(t)。出力予測: y_hat = G(jw) u をFFTで時間領域に戻したもの(前後に零詰め)。
比較対象: 2 Hz LPF済みの目標重心変位 y(t)(8試行)。
指標: 各周波数ブロックの解析区間で、平均と直線トレンドを除いた VAF = 1 - sum((y-y_hat)^2)/sum(y^2)。
 - C(Kd,T個人別・tau共通) : joint_fit_c.py の最良モデル
 - A(個人別)              : fit_models.py の共振モデル(比較用)
 - 正弦波上限             : 各ブロック窓で刺激周波数の正弦波(定数+トレンド+sin+cos)を試行ごとにフィットしたVAF。FRF型モデルが原理的に出せる上限
 - 試行間一致             : その試行と他7試行の平均とのVAF(再現性の目安)
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1220_otsubo_sweep")); sys.path.insert(0, str(HERE.parent / "261130"))
from overlay import RATE, SOURCE, load_trial, plt, source_file
from fit_models import model_a, model_c
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]

CONDITION = "study_pilot_ap_0.1_0.5hz_sweep_20cm_s_5cycles_up"
SUBJECTS = {"mori": "20261222", "suzuki_ta": "20261221"}
TRIALS = range(1, 9)
C_PARAMS = {"mori": (5.59, 0.46, 0.223), "suzuki_ta": (7.70, 1.116, 0.223)}  # Kd, T, tau (joint_fit_c_summary.csv)


def predict(time, u, fn, params):
    pad = round(20 * RATE); n = len(u) + 2 * pad
    f = np.fft.rfftfreq(n, 1 / RATE)
    x = np.zeros(n); x[pad:pad + len(u)] = u
    h = fn(params, f, True) / 1000  # ms -> s
    return np.fft.irfft(np.fft.rfft(x) * h, n)[pad:pad + len(u)]


def vaf(y, p, t):
    X = np.column_stack([np.ones_like(t), t - t.mean()])
    y0 = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]; p0 = p - X @ np.linalg.lstsq(X, p, rcond=None)[0]
    return 1 - ((y0 - p0) ** 2).sum() / (y0 ** 2).sum()


def sine_vaf(y, t, f):
    X = np.column_stack([np.ones_like(t), t - t.mean(), np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)])
    r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    X0 = X[:, :2]; y0 = y - X0 @ np.linalg.lstsq(X0, y, rcond=None)[0]
    return 1 - (r ** 2).sum() / (y0 ** 2).sum()


def main():
    a_table = pd.read_csv(HERE / "fit_models_summary.csv", encoding="utf-8-sig")
    rows, fig_data = [], {}
    for subject, date in SUBJECTS.items():
        folder = SOURCE / f"{date}_{subject}_{CONDITION.removeprefix('study_')}_001"
        stim = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]
        time = np.arange(round(stim["duration_s"] * RATE) + 1) / RATE
        loaded = [load_trial(SOURCE, t, time, subject, date, CONDITION) for t in TRIALS]
        U = np.array([v for v, *_ in loaded]); Y = np.array([t for _, t, *_ in loaded])
        ra = a_table[(a_table.subject == subject) & (a_table.model == "A  共振+遅れ")].iloc[0]
        pa = (ra.K, ra.fn, ra.zeta, ra.tau)
        pc = (C_PARAMS[subject][0], C_PARAMS[subject][1], C_PARAMS[subject][2])
        PC = np.array([predict(time, u, model_c, pc) for u in U]); PA = np.array([predict(time, u, model_a, pa) for u in U])
        fig_data[subject] = (time, Y, PC, PA, stim)
        for b in stim["frequency_blocks"]:
            f0 = b["frequency_hz"]; s, e = b["analysis_interval_s"]
            m = (time >= s) & (time <= e); t = time[m]
            for k in range(len(U)):
                others = np.delete(Y, k, axis=0).mean(axis=0)
                rows.append(dict(subject=subject, frequency_hz=f0, trial=k + 1,
                                 VAF_C=vaf(Y[k][m], PC[k][m], t), VAF_A=vaf(Y[k][m], PA[k][m], t),
                                 VAF_sine=sine_vaf(Y[k][m], t, f0), VAF_other_trials=vaf(Y[k][m], others[m], t)))
    d = pd.DataFrame(rows); d.to_csv(HERE / "waveform_vaf_by_trial.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    g = d.groupby(["subject", "frequency_hz"])[["VAF_C", "VAF_A", "VAF_sine", "VAF_other_trials"]].mean().round(3)
    g.to_csv(HERE / "waveform_vaf_summary.csv", encoding="utf-8-sig"); print(g.to_string())
    print(d.groupby("subject")[["VAF_C", "VAF_A", "VAF_sine", "VAF_other_trials"]].mean().round(3).to_string())

    fig, axes = plt.subplots(len(SUBJECTS), 1, figsize=(13, 7.5), layout="constrained")
    for ax, (subject, (time, Y, PC, PA, stim)) in zip(axes, fig_data.items()):
        mean, sd = Y.mean(0) * 1000, Y.std(0) * 1000
        ax.fill_between(time, mean - sd, mean + sd, color="#bbb", alpha=.5, lw=0, label="実測 8試行 平均±SD")
        ax.plot(time, mean, color="k", lw=1, label="実測(平均)")
        ax.plot(time, PC.mean(0) * 1000, color="#6a3d9a", lw=1.3, label="モデルC(Kd,T個人別・τ共通)")
        ax.plot(time, PA.mean(0) * 1000, color="#d44c17", lw=1, alpha=.8, label="モデルA(共振+遅れ)")
        for b in stim["frequency_blocks"]:
            s, e = b["analysis_interval_s"]; ax.axvspan(s, e, color="#cfe3f0", alpha=.25, lw=0)
            ax.text((s + e) / 2, ax.get_ylim()[1], f"{b['frequency_hz']:g} Hz", ha="center", va="top", fontsize=9)
        ax.set_title(subject); ax.set_ylabel("目標重心変位 [mm]"); ax.grid(color="#dce3eb", lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, ncol=4, fontsize=8, loc="lower left"); axes[-1].set_xlabel("時間 [s]")
    fig.savefig(HERE / "waveform_fit.png", dpi=140)

    # 周波数ブロックごとの拡大図(0.3 Hz)
    fig, axes = plt.subplots(len(SUBJECTS), 5, figsize=(16, 6), layout="constrained")
    for i, (subject, (time, Y, PC, PA, stim)) in enumerate(fig_data.items()):
        for j, b in enumerate(stim["frequency_blocks"]):
            s, e = b["analysis_interval_s"]; m = (time >= s) & (time <= e); ax = axes[i, j]
            for k in range(Y.shape[0]):
                ax.plot(time[m], Y[k][m] * 1000, color="#aaa", lw=.5)
            ax.plot(time[m], Y.mean(0)[m] * 1000, "k", lw=1.2); ax.plot(time[m], PC.mean(0)[m] * 1000, color="#6a3d9a", lw=1.5)
            ax.set_title(f"{subject} {b['frequency_hz']:g} Hz", fontsize=9); ax.grid(color="#dce3eb", lw=.5)
            ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "waveform_fit_blocks.png", dpi=130)


if __name__ == "__main__":
    main()
