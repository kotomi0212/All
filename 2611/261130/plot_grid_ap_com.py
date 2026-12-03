"""Batch comparison of recorded AP visual motion and force-derived AP COM."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "research_sync/recordings/saved"
OUTPUT = ROOT / "research_sync/results/grid_ap_com_long_rest"
RATE = 100
REST_DURATION = 100
LOWPASS = 3
DEFAULT_DELAY = 0.155  # matlab_system_id/buildSonobeFigure3.m
ROOMS = {"grid": "標準グリッド", "grid_near": "近接グリッド"}
LABELS = {"multi": "マルチコサイン", "sweep": "スイープ"}


def source_file(folder, suffix):
    return folder / f"{folder.name}_{suffix}"


def load_trials():
    for folder in sorted(SOURCE.iterdir()):
        path = source_file(folder, "metadata.json")
        if not path.is_file():
            continue
        meta = json.loads(path.read_text(encoding="utf-8-sig"))
        stimulus = meta["stimulus"]
        scene = stimulus.get("scene") or meta.get("scene") or {}
        room = scene.get("environment") or "grid"
        if room not in ROOMS or meta["termination"] != "complete":
            continue
        waveform = stimulus["waveform"]
        condition = stimulus.get("condition", "")
        if condition == "pilot_rest":
            group = "rest"
        elif waveform in {"sampled_centered_sweep", "ap_velocity_log_band_sweep", "ap_velocity_log_downsweep"}:
            group = "sweep"
        elif waveform == "pilot_acceleration_multicosine" and len(stimulus.get("frequencies_hz", [])) > 1:
            group = "multi"
        else:
            continue
        yield folder, meta, scene, room, group


def read_signals(folder, meta):
    q = pd.read_csv(source_file(folder, "quest.csv"))
    b = pd.read_csv(source_file(folder, "combalance.csv"))
    qt = q.pc_mapped_time_s.to_numpy()
    bt = b.pc_estimated_sample_time_s.to_numpy()
    elapsed = q.stimulus_elapsed_s.to_numpy()
    if not all(np.all(np.diff(t) > 0) for t in (qt, bt, elapsed)):
        raise ValueError(f"{folder.name}: nonmonotonic timestamps")

    # Existing AP force-plate COM estimate from 2611/261124/trial_signals.py.
    mass = meta["weight_estimate"]["body_mass_kg"]
    height = meta["participant"]["height_cm"] / 100
    mb, lb, jb = .978 * mass, .513 * height, .0473 * mass * height ** 2
    coefficient = -float(meta["device_parameters"]["FpAz0"]) + jb / (mb * lb) + .039 * height + lb
    com = ((b.sensor_Mx_Nm - coefficient * b.sensor_Fy_N) / (mb * 9.80665)).to_numpy()
    clock_slope, clock_offset = np.polyfit(qt - qt[0], elapsed, 1)
    com_t = (bt - qt[0]) * clock_slope + clock_offset
    velocity = q.ap_velocity_m_s.to_numpy()
    vr_acceleration = q.ap_acceleration_m_s2.to_numpy()
    com_acceleration = b.sensor_Fy_N.to_numpy() / mass
    if not all(np.isfinite(x).all() for x in (com, com_t, elapsed, velocity, vr_acceleration, com_acceleration)):
        raise ValueError(f"{folder.name}: nonfinite signals")
    return com_t, com, elapsed, velocity, q.ap_displacement_m.to_numpy(), vr_acceleration, com_acceleration


def baseline_for(folder, meta, scene, room, rest):
    key = (meta["participant"]["subject"], room, scene)
    matched = [(name, mean) for candidate, name, mean in rest if candidate == key]
    if not matched:
        return None
    same_day = [(name, mean) for name, mean in matched if name[:8] == folder.name[:8]]
    return same_day or matched


def time_aligned(signals, baseline, interval, delay):
    com_t, com, elapsed, velocity, _, vr_acceleration, com_acceleration = signals
    t = np.arange(np.ceil(com_t[0] * RATE), np.floor(com_t[-1] * RATE) + 1) / RATE
    position = np.interp(t, com_t, com)
    sos = butter(4, LOWPASS, fs=RATE, output="sos")
    filtered = sosfiltfilt(sos, position)
    v_com = np.gradient(filtered, 1 / RATE, edge_order=2)
    v_vr = np.interp(t, elapsed, velocity, left=np.nan, right=np.nan)
    v_delayed = np.interp(t - delay, elapsed, velocity, left=np.nan, right=np.nan)
    a_vr = np.interp(t, elapsed, vr_acceleration, left=np.nan, right=np.nan)
    a_delayed = np.interp(t - delay, elapsed, vr_acceleration, left=np.nan, right=np.nan)
    a_com = np.interp(t, com_t, com_acceleration)
    lo, hi = interval
    core = (t >= lo) & (t < hi) & np.isfinite(v_vr)
    compare = core & (t - delay >= lo) & np.isfinite(v_delayed)
    # Remove the observed constant force offset from the displayed acceleration.
    acceleration_mean = a_com[core].mean()
    return pd.DataFrame(dict(
        t_s=t, vr_ap_m_s=v_vr, vr_ap_at_t_minus_td_m_s=v_delayed,
        com_ap_m=position, com_ap_minus_baseline_m=position - baseline,
        com_ap_lowpass_m=filtered, com_ap_velocity_m_s=v_com,
        vr_ap_m_s2=a_vr, vr_ap_at_t_minus_td_m_s2=a_delayed, com_ap_acceleration_m_s2=a_com,
        com_ap_acceleration_centered_m_s2=a_com - acceleration_mean,
        displacement_scatter=core, velocity_scatter=compare,
        acceleration_scatter=compare & np.isfinite(a_vr) & np.isfinite(a_delayed),
    ))


def regression(x, y):
    slope, intercept = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - slope * x - intercept) ** 2) / np.sum((y - y.mean()) ** 2)
    return slope, intercept, r2


def plot_trial(path, data, interval, reference, delay, room):
    fig = plt.figure(figsize=(13.4, 9.0), layout="constrained")
    gs = fig.add_gridspec(3, 3, width_ratios=[2.15, 1, 1])
    time = data.t_s
    disp_label = "COM変位 − 100秒静止平均 [mm]"
    start, end = interval
    first = fig.add_subplot(gs[0, 0])
    time_axes = []
    for row, (col, label, color) in enumerate([
        ("vr_ap_m_s", "視覚刺激速度 [mm/s]", "#176488"),
        ("com_ap_minus_baseline_m", disp_label, "#a05223"),
        ("com_ap_velocity_m_s", "COM速度 [mm/s]", "#1f745a"),
    ]):
        ax = first if row == 0 else fig.add_subplot(gs[row, 0], sharex=first)
        time_axes.append(ax)
        ax.plot(time, data[col] * 1000, color=color, lw=.8)
        ax.set(ylabel=label, xlim=(-4.25, time.iloc[-1]))
        ax.axvline(0, color="#526272", lw=.7)
        ax.axvspan(start, end, color="#cee7d9", alpha=.4, lw=0)
        if row == 0:
            ax.set_title("1　時刻歴（緑の範囲は散布図の対象区間）")
        if row == 2:
            ax.set_xlabel("刺激開始からの時間 [s]")
        else:
            ax.tick_params(labelbottom=False)

    pos = data.loc[data.displacement_scatter]
    ax_pos = fig.add_subplot(gs[0, 1:])

    def draw_scatter(ax, points, x, y):
        return ax.scatter(x, y, c=points.t_s, vmin=start, vmax=end, cmap="viridis",
                          s=4, alpha=.48, linewidths=0, rasterized=True)

    scatter = draw_scatter(ax_pos, pos, pos.vr_ap_m_s * 1000, pos.com_ap_minus_baseline_m * 1000)
    ax_pos.set(title="2　視覚刺激速度とCOM変位差", xlabel="視覚刺激速度 [mm/s]", ylabel=disp_label)
    scatter_axes = [ax_pos]
    results = {}
    for row, quantity, label, unit, display_unit, scale, prefix in [
        (1, "velocity", "速度", "m_s", "mm/s", 1000, ""),
        (2, "acceleration", "加速度", "m_s2", "m/s²", 1, "acceleration_"),
    ]:
        points = data.loc[data[f"{quantity}_scatter"]]
        y_column = "com_ap_velocity_m_s" if quantity == "velocity" else "com_ap_acceleration_centered_m_s2"
        y = points[y_column].to_numpy()
        before = fig.add_subplot(gs[row, 1])
        after = fig.add_subplot(gs[row, 2], sharex=before, sharey=before)
        scatter_axes.extend([before, after])
        for ax, suffix, col, title in [
            (before, "zero", f"vr_ap_{unit}", "同時刻"),
            (after, "pd", f"vr_ap_at_t_minus_td_{unit}", f"{delay:g} s 前の刺激と比較"),
        ]:
            x = points[col].to_numpy()
            draw_scatter(ax, points, x * scale, y * scale)
            slope, intercept, r2 = regression(x, y)
            xs = np.array([x.min(), x.max()])
            ax.plot(xs * scale, (slope * xs + intercept) * scale, color="#b73a27", lw=1.3)
            ax.set(title=f"{row + 2}　{title}\n傾き {slope:+.4f}　R² {r2:.3f}",
                   xlabel=f"視覚刺激{label} [{display_unit}]")
            results.update({f"{prefix}slope_{suffix}": slope, f"{prefix}intercept_{suffix}_{unit}": intercept,
                            f"{prefix}r2_{suffix}": r2})
        response = "COM速度" if quantity == "velocity" else "COM加速度（区間平均差）"
        before.set_ylabel(f"{response} [{display_unit}]")
        after.tick_params(labelleft=False)
    fig.colorbar(scatter, ax=scatter_axes, label="応答時刻 [s]", shrink=.85, pad=.02)
    for ax in (*time_axes, *scatter_axes):
        ax.grid(alpha=.25)
    fig.suptitle(f"{path.stem}　｜　{ROOMS[room]}\n静止立位100秒の基準日　{reference}", fontsize=13)
    fig.savefig(path, dpi=145)
    plt.close(fig)
    return results


def plot_block(path):
    fig, ax = plt.subplots(figsize=(12.8, 3.4))
    ax.set(xlim=(0, 12.8), ylim=(0, 3.4))
    ax.axis("off")

    def box(x, y, width, label):
        ax.add_patch(Rectangle((x, y - .32), width, .64, facecolor="#edf5fa", edgecolor="#176488"))
        ax.text(x + width / 2, y, label, ha="center", va="center", fontsize=12)

    def arrow(start, end):
        ax.annotate("", end, start, arrowprops=dict(arrowstyle="->", color="#233846", lw=1.25,
                                                    shrinkA=0, shrinkB=0))

    ax.text(.6, 2.25, r"$V_{\rm VR}$", ha="center", fontsize=14)
    arrow((.98, 2.15), (1.25, 2.15))
    box(1.25, 2.15, 2.15, r"$\sigma\gamma/(1+T_v s)$")
    arrow((3.4, 2.15), (3.7, 2.15))
    box(3.7, 2.15, 1.10, r"$K_p/s$")
    arrow((4.8, 2.15), (5.30, 2.15))
    ax.add_patch(Circle((5.52, 2.15), .22, facecolor="white", edgecolor="#233846"))
    ax.text(5.43, 2.15, "+", ha="center", va="center")
    ax.text(5.58, 2.03, "−", ha="center", va="center")
    arrow((5.74, 2.15), (6.19, 2.15))
    box(6.19, 2.15, 1.3, r"$e^{-t_d s}$")
    arrow((7.49, 2.15), (7.92, 2.15))
    box(7.92, 2.15, 2.15, r"$1/(As^2-m_bg)$")
    arrow((10.07, 2.15), (10.84, 2.15))
    box(10.84, 2.15, .70, r"$s$")
    arrow((11.54, 2.15), (12.39, 2.15))
    ax.text(10.44, 2.40, r"$\bar{x}_b$", ha="center", fontsize=13)
    ax.text(12.02, 2.40, r"$\dot{\bar{x}}_b$", ha="center", fontsize=13)
    ax.plot([10.44, 10.44, 8.25], [2.15, .90, .90], color="#233846", lw=1.25)
    ax.plot(10.44, 2.15, ".", color="#233846", ms=5)
    arrow((8.25, .90), (8.02, .90))
    box(6.15, .90, 1.87, r"$K_p+K_d s$")
    ax.plot([6.15, 5.52], [.90, .90], color="#233846", lw=1.25)
    arrow((5.52, .90), (5.52, 1.93))
    ax.text(6.4, 3.02, "Fig. block1　前後方向のVR刺激に対する線形視覚フィードバック仮説",
            ha="center", fontsize=15)
    ax.text(6.4, .25, r"$\sigma$ は符号の規約。視覚経路を通った速度を積分して目標COM位置を作る仮説。",
            ha="center", fontsize=11)
    for extension in ("png", "svg"):
        fig.savefig(path.with_suffix(f".{extension}"), dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--pd-delay", type=float, default=DEFAULT_DELAY)
    args = parser.parse_args()
    if not np.isfinite(args.pd_delay) or args.pd_delay < 0:
        parser.error("--pd-delay must be finite and nonnegative")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "Meiryo", "font.size": 9, "svg.fonttype": "path"})

    rest, active, excluded = [], [], []
    for folder, meta, scene, room, group in load_trials():
        stimulus = meta["stimulus"]
        if group == "rest" and stimulus["duration_s"] < REST_DURATION:
            continue
        if (meta.get("weight_estimate") or {}).get("body_mass_kg") is None:
            excluded.append({"trial": folder.name, "reason": "体重推定値なし"})
            continue
        if group != "rest":
            active.append((folder, meta, scene, room, group))
            continue
        t, com, _, velocity, displacement, _, _ = read_signals(folder, meta)
        if not (np.allclose(velocity, 0) and np.allclose(displacement, displacement[0])):
            raise ValueError(f"{folder.name}: visual motion marked as rest")
        if t[0] > 0 or t[-1] < REST_DURATION - .1:
            raise ValueError(f"{folder.name}: COM recording does not cover the 100 s rest trial")
        key = (meta["participant"]["subject"], room, scene)
        rest.append((key, folder.name, com[(t >= 0) & (t < REST_DURATION)].mean()))

    rows = []
    for folder, meta, scene, room, group in active:
        matched = baseline_for(folder, meta, scene, room, rest)
        if matched is None:
            excluded.append({"trial": folder.name, "reason": "同一被験者・同一グリッド設定の100秒静止試行なし"})
            continue
        names, means = zip(*matched)
        baseline = np.mean(means)
        days = sorted({name[:8] for name in names})
        relation = "同日" if days == [folder.name[:8]] else "別日"
        reference = "・".join(f"{day[:4]}-{day[4:6]}-{day[6:]}" for day in days) + f"（{relation}）"
        signals = read_signals(folder, meta)
        stimulus = meta["stimulus"]
        interval = stimulus.get("analysis_interval_s") or [0, stimulus["duration_s"]]
        data = time_aligned(signals, baseline, interval, args.pd_delay)
        stem = out / folder.name
        data.to_csv(stem.with_suffix(".csv"), index=False, float_format="%.9g")
        fits = plot_trial(stem.with_suffix(".png"), data, interval, reference, args.pd_delay, room)
        rows.append(dict(trial=folder.name, subject=meta["participant"]["subject"], group=group, room=room,
                         baseline_com_m=baseline, rest_reference=reference, rest_trials=";".join(names),
                         com_start_s=signals[0][0], start_s=interval[0],
                         end_s=interval[1], delay_s=args.pd_delay, n_displacement=int(data.displacement_scatter.sum()),
                         n_velocity=int(data.velocity_scatter.sum()),
                         n_acceleration=int(data.acceleration_scatter.sum()),
                         com_acceleration_mean_m_s2=data.loc[data.displacement_scatter, "com_ap_acceleration_m_s2"].mean(),
                         **fits))
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(excluded).to_csv(out / "excluded.csv", index=False, encoding="utf-8-sig")
    plot_block(out / "block1")
    write_index(out, rows, args.pd_delay)
    print(pd.DataFrame(rows).groupby(["group", "subject"]).size())


def write_index(out, rows, delay):
    sections = []
    for group, label in LABELS.items():
        selected = [r for r in rows if r["group"] == group]
        if not selected:
            continue
        entries = []
        for r in selected:
            stem = r["trial"]
            ref = r["rest_reference"]
            entries.append(f'<tr><td><a href="{stem}.png">{stem}</a></td><td>{ROOMS[r["room"]]}</td>'
                           f'<td>{ref}</td><td>{r["slope_zero"]:+.4f} → {r["slope_pd"]:+.4f}<br>'
                           f'R² {r["r2_zero"]:.3f} → {r["r2_pd"]:.3f}</td>'
                           f'<td>{r["acceleration_slope_zero"]:+.4f} → {r["acceleration_slope_pd"]:+.4f}<br>'
                           f'R² {r["acceleration_r2_zero"]:.3f} → {r["acceleration_r2_pd"]:.3f}</td>'
                           f'<td><a href="{stem}.csv">CSV</a></td></tr>')
        sections.append(f'<h2>{label}（{len(selected)}試行）</h2><table><thead><tr><th>試行・図</th>'
                        '<th>環境</th><th>100秒静止立位の計測日</th><th>速度の回帰</th><th>加速度の回帰</th><th>データ</th>'
                        '</tr></thead><tbody>' + "".join(entries) + '</tbody></table>')
    (out / "index.html").write_text(f"""<!doctype html>
<html lang="ja"><meta charset="utf-8"><title>グリッド部屋の前後刺激とCOM</title>
<style>
body{{font: 15px/1.65 sans-serif;max-width:1180px;margin:36px auto;padding:0 18px;color:#233846}}
table{{border-collapse:collapse;width:100%;margin-bottom:32px}}
td,th{{padding:6px 10px;text-align:left;border-bottom:1px solid #dbe5eb}}
thead{{background:#edf5fa}} a{{color:#165b80}} img{{max-width:100%}}
</style>
<h1>グリッド部屋の前後刺激とCOM（100秒静止立位あり）</h1>
<p>試行名から、時刻歴3段、視覚刺激速度とCOM変位差、視覚刺激速度とCOM速度、
視覚刺激加速度とCOM加速度（図4）を開けます。
赤線は切片付き直線回帰。速度・加速度の傾きとR²は、同時刻 → 無駄時間 {delay:g} 秒補正後の順です。</p>
<p><a href="summary.csv">回帰・基準の一覧CSV</a> ／ <a href="excluded.csv">算出を見送った試行CSV</a>
 ／ <a href="block1.svg">ブロック線図SVG</a></p>
{''.join(sections)}
<h2>ブロック線図と予備実験での見方</h2>
<p><img src="block1.png" alt="視覚一次遅れと無駄時間付きPD制御の仮説"></p>
<p>無駄時間をそろえた点群が直線に近ければ、その傾きがこの入力・出力間の有効ゲインの候補です。
一次遅れ、身体・PDの動特性、自発動揺や計測ノイズが散布に影響します。
この図のモデルでは、閉ループが安定なら定常の速度比は σγKp/(Kp−m<sub>b</sub>g) です。
定常応答で視覚経路の γ を求めるには、符号と身体・PDの係数を定めます。その後、過渡応答で時定数とモデル次数を比較できます。</p>
<h2>処理条件</h2>
<p>計測ソフトの保存済み完了試行。環境が未記録の旧形式はQuest側の既定値（標準グリッド）を適用。
速度はQuestの記録値、COMは床反力・モーメントから推定（従来のAP符号と算出式）。
Questの記録時計から試行時刻へ写像し、COMを100 Hzに線形補間。COM速度は変位に3 Hz・4次Butterworthを往復適用してから中央差分。
変位の図は低域通過処理前のCOMから基準値を引いています。
図4の刺激加速度はQuest記録値、COM加速度は前後方向の床反力 F<sub>y</sub> を体重推定から得た質量 M で割った値です。
COM加速度は試行内の解析区間平均を引いて表示します。元の値と平均差はCSVに収録。
加速度は100 Hzへの時間補間を行い、追加フィルターは適用していません。
CSVはSI単位、図の変位・速度・加速度はそれぞれmm・mm/s・m/s²です。</p>
<p>静止基準は同一被験者・同じ室内設定の100秒静止試行で、各試行の静止区間の平均COMを等重み平均。
同日の100秒静止試行がある場合は同日の値を使用。瀬口のスイープは11月28日、100秒静止立位は11月29日の別日計測。
マルチコサインには同じグリッド設定の100秒静止試行が揃っていません。
刺激速度はQuestの記録開始時刻から表示し、開始前のCOMは床反力計の記録から算出。
散布図は設定の解析区間を使用。補正ではCOMの応答(t)を刺激の値(t−{delay:g} s)に対応させます。
同時刻の回帰にも同じ応答サンプルを使用。{delay:g}秒は既存PDモデルの設定値で、刺激表示・床反力計の遅延は未校正です。</p>
</html>""", encoding="utf-8")


if __name__ == "__main__":
    main()
