"""各試行の Mx・Fy に 2 Hz LPF(4次バターワース、ゼロ位相; cop_lpf2hz.py と同条件)をかけてから x_b=(Mx - c Fy)/(m_b g) を求め、試行平均する。
式は線形なので x_b そのものに2 Hz LPFをかけたものと一致する。追加処理は2 Hz LPFのみ。補間(100 Hz)と-3〜-1 s平均のオフセット除去は cop_lpf2hz.py と同じ。
上段=平均COP(AP) 2 Hz LPF(cop_lpf2hz_*.csv)、下段=平均 x_b。"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
import cop_movie as m
from overlay import SOURCE, source_file

RATE = m.RATE; HERE = Path(__file__).resolve().parent
TR = {"suzuki_ta": ("20261221", range(1, 11)), "mori": ("20261222", range(1, 11)),
      "otsubo": ("20261222", range(11, 19)), "seguchi": ("20261222", range(101, 109))}
SOS = butter(4, 2, fs=RATE, output="sos")


def xb(s, date, t):
    folder = SOURCE / f"{date}_{s}_{m.CONDITION.removeprefix('study_')}_{t:03}"
    meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig")); assert meta["termination"] == "complete"
    dur = meta["stimulus"]["duration_s"]
    q = pd.read_csv(source_file(folder, "quest.csv")); b = pd.read_csv(source_file(folder, "combalance.csv"))
    qt, el = q.pc_mapped_time_s.to_numpy(), q.stimulus_elapsed_s.to_numpy()
    sl, off = np.polyfit(qt - qt[0], el, 1); tc = (b.pc_estimated_sample_time_s.to_numpy() - qt[0]) * sl + off
    mass = meta["weight_estimate"]["body_mass_kg"]; h = meta["participant"]["height_cm"] / 100
    mb, lb, jb = .978 * mass, .513 * h, .0473 * mass * h ** 2
    c = -float(meta["device_parameters"]["FpAz0"]) + jb / (mb * lb) + .039 * h + lb
    tt = np.arange(np.ceil(tc[0] * RATE), np.floor(tc[-1] * RATE) + 1) / RATE
    mx, fy = (sosfiltfilt(SOS, np.interp(tt, tc, b[k].to_numpy())) for k in ("sensor_Mx_Nm", "sensor_Fy_N"))
    x = (mx - c * fy) / (mb * 9.80665); x -= x[(tt >= -3) & (tt < -1)].mean()
    grid = np.arange(0, round(dur * RATE) + 1) / RATE
    return grid, 1000 * np.interp(grid, tt, x)


blocks = json.loads(source_file(SOURCE / f"20261222_mori_{m.CONDITION.removeprefix('study_')}_001", "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]["frequency_blocks"]
fig, axes = plt.subplots(2, 4, figsize=(24, 6.5), layout="constrained", sharex=True)
for j, (s, (date, trials)) in enumerate(TR.items()):
    xs = []
    for t in trials: g, x = xb(s, date, t); xs.append(x)
    mean = np.mean(xs, 0); cop = pd.read_csv(HERE / f"cop_lpf2hz_{s}.csv")
    pd.DataFrame(dict(time_s=g, cop_ap_lpf2hz_mean_mm=cop["mean"], xb_lpf2hz_forces_mean_mm=mean)).to_csv(HERE / f"xb_lpf2hz_{s}.csv", index=False, float_format="%.5g")
    lim = 1.1 * max(cop["mean"].abs().max(), np.abs(mean).max())
    for i, (y, lab) in enumerate([(cop["mean"], "平均COP(AP) 2 Hz LPF [mm]"), (mean, r"平均 $x_b$（Mx,Fyに2 Hz LPF）[mm]")]):
        ax = axes[i, j]; ax.plot(g, y, color=m.COL[s], lw=1.6); ax.set_ylim(-lim, lim); ax.set_ylabel(lab, fontsize=9)
        for b in blocks: ax.axvline(b["analysis_interval_s"][0], color="#dce3eb", lw=.6, zorder=0)
        ax.axhline(0, color="#dce3eb", lw=.6); ax.set_xlim(0, g[-1]); ax.spines[["top", "right"]].set_visible(False)
    axes[0, j].set_title(f"{s}（n={len(xs)}、縦軸 ±{lim:.0f} mm）", color=m.COL[s]); axes[1, j].set_xlabel("時間 [s]")
    print(s, "std cop/xb", round(cop["mean"].std(), 2), round(mean.std(), 2), "corr", round(np.corrcoef(cop["mean"], mean)[0, 1], 3))
fig.suptitle(r"試行平均: COP(AP) 2 Hz LPF（上）と、同じ2 Hz LPFをかけた Mx・Fy から求めた $x_b$（下）", fontsize=13)
plt.rcParams["svg.fonttype"] = "none"
fig.savefig(HERE / "xb_lpf2hz.png", dpi=80); fig.savefig(HERE / "xb_lpf2hz.svg")
