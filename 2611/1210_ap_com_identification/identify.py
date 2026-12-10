"""Identify the December AP visual displacement to estimated COM response."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import butter, lsim, sosfiltfilt

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "2611/261130"))
from analyze_1208_com import fit as harmonic_fit
from plot_grid_ap_com import SOURCE, read_signals, source_file

SINE_SUBJECTS = ("kamiya", "otsubo", "takato")
CONSTANT_SUBJECTS = ("iwamoto", "kamiya", "mori", "otsubo", "sakamoto", "seguchi", "takato", "tao")
FREQUENCIES = np.arange(1, 6) / 10
SPEEDS = (5, 10, 50, 100, 500)
DT = .01
OBSERVED = "#096e89"
PREDICTED = "#af482a"
plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})


def recording(folder):
    meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))
    assert meta["termination"] == "complete" and meta["review_decision"] == "saved", folder
    assert meta["stimulus"]["scene"]["environment"] == "corridor", folder
    return meta


def signals(folder, meta):
    ct, com, qt, _, disp, _, _ = read_signals(folder, meta)
    assert max(np.diff(ct).max(), np.diff(qt).max()) < .1, folder
    b = pd.read_csv(source_file(folder, "combalance.csv"), usecols=["sensor_Fz_N"])
    return ct, com * 1000, qt, disp * 1000, b.sensor_Fz_N.to_numpy()


def sine_response(folder, meta):
    ct, com, qt, disp, load = signals(folder, meta)
    stim = meta["stimulus"]
    assert stim["waveform"] == "ap_position_stepped_sine"
    assert stim["cycles_per_frequency"] == 5
    assert np.allclose(sorted(b["frequency_hz"] for b in stim["frequency_blocks"]), FREQUENCIES)
    rows = []
    for block in stim["frequency_blocks"]:
        f = block["frequency_hz"]
        start, end = block["analysis_interval_s"]
        assert np.isclose((end - start) * f, 5)
        lo = end - 4 / f
        assert max(qt[0], ct[0]) <= start and min(qt[-1], ct[-1]) >= end, folder
        m = (ct >= start) & (ct < end)
        assert (load[m] > 20).all(), folder
        t = ct[m]
        x, y = np.interp(t, qt, disp), com[m]
        last4 = t >= lo
        amp, h, r2, _ = harmonic_fit(t[last4], x[last4], y[last4], f)
        _, h5, _, _ = harmonic_fit(t, x, y, f)
        cycles = []
        for k in range(4):
            j = (t >= lo + k / f) & (t < lo + (k + 1) / f)
            a, _, _, _ = harmonic_fit(t[j], x[j], y[j], f)
            cycles.append(a)
        u, v = np.array(cycles).T
        repeatability = abs(np.vdot(u, v))**2 / (np.vdot(u, u).real * np.vdot(v, v).real)
        expected = block["displacement_amplitude_m"] * 1000
        assert abs(abs(amp[0]) / expected - 1) < .01, folder
        rows.append(dict(
            subject=meta["participant"]["subject"], trial=folder.name,
            peak_speed_cm_s=round(100 * stim["velocity_amplitude_m_s"]), direction=stim["direction"],
            frequency_hz=f, start_s=lo, end_s=end, samples=int(last4.sum()),
            input_amplitude_mm=abs(amp[0]), com_amplitude_mm=abs(amp[1]),
            H_real=h.real, H_imag=h.imag, gain_m_m=abs(h), phase_deg=np.angle(h, deg=True),
            coherence_4cycles=np.clip(repeatability, 0, 1), com_partial_r2=r2[1],
            gain_all5_m_m=abs(h5), phase_all5_deg=np.angle(h5, deg=True),
            phase_change_vs_all5_deg=np.angle(h / h5, deg=True),
        ))
    return rows


def summarize_frf(trials, by):
    data = trials.groupby(by, as_index=False).agg(
        H_real=("H_real", "mean"), H_imag=("H_imag", "mean"),
        mean_coherence_4cycles=("coherence_4cycles", "mean"),
        mean_com_partial_r2=("com_partial_r2", "mean"), trials=("trial", "size"),
    )
    h = data.H_real.to_numpy() + 1j * data.H_imag.to_numpy()
    return data.assign(gain_m_m=abs(h), phase_deg=np.angle(h, deg=True))


def frequency_response(p, f):
    gain, fn, damping, delay = p
    s = 1j * f / fn
    return gain * s / (s*s + 2*damping*s + 1) * np.exp(-2j*np.pi*f*delay)


def fit_model(records):
    f = records.frequency_hz.to_numpy()
    h = records.H_real.to_numpy() + 1j * records.H_imag.to_numpy()

    def residual(p):
        e = frequency_response(p, f) - h
        return np.r_[e.real, e.imag]

    lower = [-np.inf, .025, .25, 0]
    upper = [np.inf, 2., 4., 1.]
    scale = max(abs(h).max(), 1e-4)
    fits = [least_squares(residual, (sign*scale, fn, .8, delay),
                         bounds=(lower, upper), x_scale=[scale, .3, 1, .3],
                         max_nfev=1500, gtol=1e-12, ftol=1e-11, xtol=1e-11)
            for sign in (-1, 1) for fn in (.08, .25, .6) for delay in (.05, .45, .9)]
    optimum = min((result for result in fits if result.success), key=lambda result: result.cost)
    return optimum.x


def predict(p, t, u):
    gain, fn, damping, delay = p
    wn = 2 * np.pi * fn
    delayed = np.interp(t - delay, t, u, left=u[0])
    _, y, _ = lsim(([gain*wn, 0], [1, 2*damping*wn, wn**2]), delayed, t-t[0])
    return y


def rmse(e):
    return np.sqrt(np.mean(e**2))


def constant_trial(folder, meta, p):
    ct, com, qt, disp, load = signals(folder, meta)
    st = meta["stimulus"]
    assert st["waveform"] == "ap_constant_velocity_pair"
    t0, t1 = st["baseline_interval_s"]
    assert t0 == 0
    end = st["duration_s"]
    assert qt[0] < .05 and qt[-1] > end - .05 and ct[0] <= t0 and ct[-1] >= end - .05, folder
    assert (load[(ct >= t0) & (ct < end)] > 20).all(), folder
    t_full = ct[0] + np.arange(int((ct[-1] - ct[0]) / DT) + 1) * DT
    y_full = sosfiltfilt(butter(4, 3, fs=1 / DT, output="sos"), np.interp(t_full, ct, com))
    t = np.arange(0, end, DT)
    t = t[t <= t_full[-1]]
    y = np.interp(t, t_full, y_full)
    u = np.interp(t, qt, disp)
    baseline = (t >= t0) & (t < t1)
    u -= u[baseline].mean()
    y -= y[baseline].mean()
    y_hat = predict(p, t, u)
    obs = pd.DataFrame(dict(t_s=t, stimulus_mm=u, com_mm=y, predicted_mm=y_hat))
    motion = [(block["direction"], *block["motion_interval_s"]) for block in st["motion_blocks"]]
    windows = {"full_0_94s": np.ones(len(t), dtype=bool), "motion": np.zeros(len(t), dtype=bool),
               "starts_5s": np.zeros(len(t), dtype=bool), "stops_5s": np.zeros(len(t), dtype=bool)}
    for direction, start, stop in motion:
        windows["motion"] |= (t >= start) & (t < stop)
        windows["starts_5s"] |= (t >= start) & (t < start + 5)
        windows["stops_5s"] |= (t >= stop) & (t < stop + 5)
        windows[direction] = (t >= start) & (t < stop)
    rows = []
    for name, m in windows.items():
        a, b = y[m], y_hat[m]
        error, zero = rmse(a-b), rmse(a)
        rows.append(dict(window=name, n=len(a), rmse_mm=error, zero_baseline_rmse_mm=zero,
                         skill_vs_zero=1-(error/zero)**2,
                         correlation=np.corrcoef(a, b)[0, 1] if np.std(b) > 0 else np.nan,
                         com_peak_abs_mm=abs(a).max(), prediction_peak_abs_mm=abs(b).max()))
    return obs, motion, rows


def save_csv(data, name):
    data.to_csv(OUT / name, index=False, encoding="utf-8-sig", float_format="%.9g")


def checks():
    t = np.arange(0, 100, DT)
    x = np.cos(2*np.pi*.2*t)
    y = 2*np.cos(2*np.pi*.2*t + np.pi/6) + .3*t
    _, h, _, _ = harmonic_fit(t, x, y, .2)
    np.testing.assert_allclose(h, 2*np.exp(1j*np.pi/6), atol=1e-9)
    p = [0.12, .3, .7, .155]
    sim = predict(p, t, x)
    _, h, _, _ = harmonic_fit(t[5000:], x[5000:], sim[5000:], .2)
    np.testing.assert_allclose(h, frequency_response(p, .2), rtol=1e-4)


def main():
    checks()
    folders = sorted(p for p in SOURCE.iterdir() if p.is_dir())
    sine = [p for p in folders if p.name.startswith("20261210_") and "_ap_stepped_sine_" in p.name
            and p.name.split("_")[1] in SINE_SUBJECTS]
    trials = pd.DataFrame([row for folder in sine for row in sine_response(folder, recording(folder))])
    assert len(sine) == 12 and len(trials) == 60
    assert len(trials.groupby(["subject", "peak_speed_cm_s", "direction"])) == 12
    by_speed = summarize_frf(trials, ["subject", "peak_speed_cm_s", "frequency_hz"])
    by_person = summarize_frf(trials, ["subject", "frequency_hz"])
    pooled = summarize_frf(trials, ["frequency_hz"])
    models = {"all": fit_model(by_person)}
    for subject in SINE_SUBJECTS:
        models[subject] = fit_model(by_person[by_person.subject != subject])
    predictions = frequency_response(models["all"], pooled.frequency_hz.to_numpy())
    pooled["model_gain_m_m"] = abs(predictions)
    pooled["model_phase_deg"] = np.angle(predictions, deg=True)
    cv_rows = []
    for subject, data in by_person.groupby("subject"):
        h = data.H_real.to_numpy() + 1j * data.H_imag.to_numpy()
        h_hat = frequency_response(models[subject], data.frequency_hz.to_numpy())
        cv_rows.append(dict(subject=subject, complex_rmse=rmse(abs(h-h_hat)),
                            zero_complex_rmse=rmse(abs(h))))
    params = []
    for excluded, p in models.items():
        training = [s for s in SINE_SUBJECTS if s != excluded]
        params.append(dict(excluded=None if excluded == "all" else excluded, training_subjects=training,
                           K=p[0], natural_frequency_hz=p[1], damping_ratio=p[2], delay_s=p[3]))
    (OUT / "model.json").write_text(json.dumps(dict(
        form="K*(s/wn)/((s/wn)^2+2*zeta*(s/wn)+1)*exp(-s*delay)", models=params,
        bounds=dict(natural_frequency_hz=[.025, 2.], damping_ratio=[.25, 4.], delay_s=[0., 1.]),
        frf_leave_one_subject_out=cv_rows,
    ), indent=2), encoding="utf-8")
    for frame, name in ((trials, "sine_trials.csv"), (by_speed, "sine_subject_speed.csv"),
                        (by_person, "sine_subject.csv"), (pooled, "sine_group_model.csv")):
        save_csv(frame, name)
    speeds = {}
    trial_metrics = []
    series = []
    for folder in folders:
        if not folder.name.startswith(("20261207_", "20261208_")) or "_94s_ap_constant_" not in folder.name:
            continue
        meta = recording(folder)
        subject = meta["participant"]["subject"]
        speed = round(100 * meta["stimulus"]["velocity_m_s"])
        model = subject if subject in SINE_SUBJECTS else "all"
        obs, motion, metrics = constant_trial(folder, meta, models[model])
        assert (subject, speed) not in speeds
        annotation = dict(subject=subject, speed_cm_s=speed, trial=folder.name,
                          training_subjects=",".join(s for s in SINE_SUBJECTS if s != model))
        for row in metrics:
            row.update(annotation)
        speeds[subject, speed] = obs, motion, metrics[0]
        trial_metrics.extend(metrics)
        series.append(obs.assign(**annotation))
    assert set(speeds) == {(s, v) for s in CONSTANT_SUBJECTS for v in SPEEDS}
    metric = pd.DataFrame(trial_metrics)
    save_csv(metric, "constant_metrics.csv")
    time_data = pd.concat(series, ignore_index=True)
    save_csv(time_data, "constant_timeseries.csv.gz")
    print(pd.DataFrame(params).to_string(index=False))
    print(pooled.to_string(index=False))
    print(metric.groupby(["window", "speed_cm_s"])[
        ["rmse_mm", "zero_baseline_rmse_mm", "skill_vs_zero"]].median().round(3).to_string())
    plot_frequency(trials, by_person, models["all"])
    for speed in SPEEDS:
        plot_constant(speeds, speed)
    make_report(by_person, by_speed, pooled, metric, params, cv_rows)


def plot_frequency(trials, by_person, params):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True, sharey="row",
                             layout="constrained")
    fig.suptitle("視覚刺激の変位 → 推定AP COM変位｜改良版の段階正弦波 3人", fontsize=15)
    dense = np.linspace(.1, .5, 500)
    model = frequency_response(params, dense)
    for j, subject in enumerate(SINE_SUBJECTS):
        data = trials[trials.subject == subject]
        mean = by_person[by_person.subject == subject]
        for row, col, label in ((0, "gain_m_m", "ゲイン [mm/mm]"), (1, "phase_deg", "位相差 [°]")):
            ax = axes[row, j]
            if row == 0:
                ax.set_title(subject)
                ax.set_yscale("log")
            else:
                ax.set(ylim=(-190, 190), yticks=[-180, -90, 0, 90, 180], xlabel="周波数 [Hz]")
                ax.axhline(0, color=".65", linewidth=.6)
            if j == 0:
                ax.set_ylabel(label)
            for (speed, direction), frame in data.groupby(["peak_speed_cm_s", "direction"]):
                marker = "^" if direction == "up" else "v"
                color = "#3f8b9d" if speed == 5 else "#8362aa"
                dx = {5: -.005, 10: .005}[speed] + (-.0015 if direction == "up" else .0015)
                ax.scatter(frame.frequency_hz+dx, frame[col], s=20, color=color, alpha=.65,
                           marker=marker, label=f"{speed} cm/s {'上り' if direction == 'up' else '下り'}")
            curve = abs(model) if row == 0 else np.angle(model, deg=True)
            if row == 1:
                curve[np.flatnonzero(abs(np.diff(curve)) > 180)+1] = np.nan
            ax.plot(dense, curve, "--", color=PREDICTED, lw=1.35, label="3人で同定したモデル")
            ax.plot(mean.frequency_hz, mean[col], "o", mfc="white", mec="#172b37", ms=5.7,
                    linestyle="none", label="4条件の複素平均")
            ax.set(xticks=FREQUENCIES, xlim=(.081, .519))
            ax.grid(alpha=.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    fig.savefig(OUT / "sine_gain_phase.png", dpi=165)
    plt.close(fig)


def plot_constant(data, speed):
    fig, axes = plt.subplots(4, 2, figsize=(11.7, 8.5), sharex=True, sharey=True,
                             layout="constrained")
    fig.suptitle(f"等速 {speed} cm/s｜推定AP COMの実測系列と予測（8人）", fontsize=15)
    for i, (ax, subject) in enumerate(zip(axes.flat, CONSTANT_SUBJECTS)):
        frame, motion, stats = data[subject, speed]
        for direction, start, stop in motion:
            ax.axvspan(start, stop, color="#bcd1d8" if direction == "forward" else "#decfc2", alpha=.33)
        ax.axhline(0, color=".60", linewidth=.6)
        ax.plot(frame.t_s[::5], frame.com_mm[::5], color=OBSERVED, lw=1.0, label="実測系列（推定COM）")
        ax.plot(frame.t_s[::5], frame.predicted_mm[::5], "--", color=PREDICTED, lw=1.2,
                label="刺激変位からの予測")
        ax.set_title(f"{subject}   RMSE {stats['rmse_mm']:.1f} mm", loc="left", fontsize=10)
        ax.set(xlim=(0, 94), xticks=[0, 5, 20, 37, 50, 57, 72, 89])
        if i % 2 == 0:
            ax.set_ylabel("COM変位 [mm]")
        if i >= 6:
            ax.set_xlabel("刺激経過時間 [s]")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(OUT / f"constant_{speed:03d}cm_s.png", dpi=155)
    plt.close(fig)


def make_report(by_person, by_speed, pooled, metrics, params, cv_rows):
    full = metrics[metrics.window == "full_0_94s"]
    comparison = full.groupby("speed_cm_s").agg(
        RMSE_mm=("rmse_mm", "median"), zero_RMSE_mm=("zero_baseline_rmse_mm", "median"),
        predicted_peak_mm=("prediction_peak_abs_mm", "median"), observed_peak_mm=("com_peak_abs_mm", "median"),
        wins=("skill_vs_zero", lambda x: int((x > 0).sum())),
    )
    comparison["start_RMSE_mm"] = metrics[metrics.window == "starts_5s"].groupby("speed_cm_s").rmse_mm.median()
    comparison["stop_RMSE_mm"] = metrics[metrics.window == "stops_5s"].groupby("speed_cm_s").rmse_mm.median()
    comparison["motion_RMSE_mm"] = metrics[metrics.window == "motion"].groupby("speed_cm_s").rmse_mm.median()
    comparison = comparison.reset_index()
    save_csv(comparison, "constant_speed_summary.csv")
    cols = ["subject", "frequency_hz", "gain_m_m", "phase_deg", "mean_coherence_4cycles", "mean_com_partial_r2"]
    main_model = params[0]
    cv = pd.DataFrame(cv_rows)
    cv_ratio = cv.complex_rmse / cv.zero_complex_rmse
    def table(d):
        return d.to_html(index=False, border=0, float_format=lambda x: f"{x:.4g}")

    links = [
        ("sine_trials.csv", "正弦波の試行別60点"),
        ("sine_subject_speed.csv", "正弦波の被験者・速度別30点"),
        ("sine_subject.csv", "正弦波の被験者別15点"),
        ("sine_group_model.csv", "群平均とモデル5点"),
        ("constant_metrics.csv", "等速の試行・区間別精度"),
        ("constant_speed_summary.csv", "等速の速度別要約"),
        ("constant_timeseries.csv.gz", "等速の刺激・実測・予測時系列（100 Hz、圧縮CSV）"),
        ("model.json", "モデル係数と正弦波の被験者外評価"),
        ("identify.py", "再現用Pythonコード"),
    ]
    downloads = "".join(f'<li><a href="{file}">{label}</a></li>' for file, label in links)
    pictures = "".join(f'<h3 id="speed-{s}">{s} cm/s</h3><a href="constant_{s:03d}cm_s.png">'
                       f'<img src="constant_{s:03d}cm_s.png" alt="{s} cm/sの8人の実測と予測"></a>'
                       for s in SPEEDS)
    toc = "　".join(f'<a href="#speed-{s}">{s} cm/s</a>' for s in SPEEDS)
    report = f"""<!doctype html>
<html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>視覚刺激から前後方向COM変位の同定</title>
<style>
body {{font:16px/1.7 system-ui,sans-serif; margin:32px auto; width:min(1100px,94%); color:#182e3b}}
img {{width:100%; height:auto}} section {{margin:32px 0}}
.table {{overflow:auto}} th,td {{padding:5px 12px;white-space:nowrap;text-align:right}}
table {{border-collapse:collapse;font-variant-numeric:tabular-nums}} th {{background:#edf3f5}}
tr:nth-child(even) {{background:#f4f7f8}} a {{color:#096982}} code {{white-space:normal}}
</style>
<h1>視覚刺激の変位から前後方向COM変位を同定</h1>
<p>0.1〜0.5 Hzのゲイン・位相を3人分推定した。等速5・10 cm/sの94秒全体の予測誤差は、刺激前のCOM平均を一定とする基準と同程度だった。100・500 cm/sではもとの正弦波からの外挿で誤差が増えた。</p>
<section>
<h2>改良版の正弦波3人</h2>
<p>12月10日の kamiya・otsubo・takato。5／10 cm/sのピーク速度と上り／下りを組み合わせた各4試行。各周波数の末尾4周期で定数・一次トレンド・sin・cosを同時に最小二乗推定し、COMと刺激の複素振幅の比を求めた。位相はCOM−刺激。点の表示では条件の重なりを避けるため横位置を微調整した。</p>
<img src="sine_gain_phase.png" alt="正弦波3人の周波数ごとのゲインと位相、全員モデル">
<h3>被験者ごとのゲインと位相</h3><div class="table">{table(by_person[cols])}</div>
<p>条件平均は複素応答の実部・虚部を平均してからゲインと位相に変換した。coherenceは4周期の整合性の記述値。partial R²は定数・一次トレンドを除いた後の刺激周波数成分の説明率。</p>
<details><summary>速度別の数値</summary><div class="table">{table(by_speed[["peak_speed_cm_s", *cols]])}</div></details>
<details><summary>3人の平均とモデルの数値</summary><div class="table">{table(pooled)}</div></details>
</section>
<section>
<h2>等速8人の実測と予測</h2>
<p>12月7日・8日の40試行。水色の背景は前進、薄茶は後退。実測系列は床反力とモーメントから推定したCOMに3 Hzのゼロ位相ローパスを適用し、0〜5秒の平均を引いた。予測は記録された刺激変位だけを入力し、ゼロ初期状態から計算した。等速試行のCOMで予測を調整していない。</p>
<p>各行のRMSEは94秒全体の8人の中央値。zero_RMSEは刺激前のCOM平均を一定に保つ基準予測の誤差。winsはその基準よりRMSEが小さかった人数。開始と停止の誤差は前進・後退の各直後5秒をそれぞれ連結して計算した。</p>
<div class="table">{table(comparison)}</div>
<p>{toc}</p>
{pictures}
</section>
<section>
<h2>同定モデルと適用範囲</h2>
<p>複素周波数応答に、安定な2次バンドパスと遅延を当てはめた。形は <code>H(s) = K(s/ωn) / [(s/ωn)² + 2ζ(s/ωn) + 1] × exp(−s τ)</code>、ωn = 2π fn。全員モデルは K = {main_model['K']:.5g}、fn = {main_model['natural_frequency_hz']:.4g} Hz、ζ = {main_model['damping_ratio']:.4g}、τ = {main_model['delay_s']:.4g} s。探索範囲は fn 0.025–2 Hz、ζ 0.25–4、τ 0–1秒。等速8人中の重複3人には本人を除いた2人モデル、残り5人には3人モデルを使った。</p>
<p>全員モデルの減衰比は探索上限に達した。正弦波で本人を外したときの複素応答のRMSEは、3人全員で応答ゼロを予測した場合の誤差を上回った（{cv_ratio.min():.2f}〜{cv_ratio.max():.2f}倍）。共通モデルの係数と被験者外予測には不確かさがある。</p>
<p>モデルは一定の刺激変位への定常応答をゼロと仮定している。正弦波の同定帯域は0.1〜0.5 Hz。等速30秒の低周波成分は帯域外であり、50・100・500 cm/sは提示速度も学習条件外。5・10 cm/sでも等速区間の総変位は正弦波より大きい。推定COMは既存の床反力式と既定の身体係数に依存し、装置間の前後符号は既存解析の規約に従った。時計は記録値で合わせた。装置と表示の遅延には独立した校正がないため、τは装置の影響も含むモデル係数として扱う。</p>
<p>結果の再生成はワークスペースのルートから <code>.venv/Scripts/python.exe -B -X utf8 2611/1210_ap_com_identification/identify.py</code>。</p>
</section>
<section><h2>数値と再現用コード</h2><ul>{downloads}</ul></section>
</html>
"""
    (OUT / "index.html").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()

