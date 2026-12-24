"""各試行の Mx・Fy に 2 Hz LPF(4次バターワース、ゼロ位相)をかけ、x_b=(Mx - c Fy)/(m_b g) を各試行で求めた時刻歴。
全試行(被験者ごとに列)＋試行平均(最下段) = 11,11,9,9段。追加処理: 100 Hz格子への線形補間、-3〜-1 sの平均を引くオフセット除去のみ。"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
import cop_movie as m
from overlay import SOURCE, source_file

RATE = m.RATE; HERE = Path(__file__).resolve().parent
SOS = butter(4, 2, fs=RATE, output="sos")
TR = {"suzuki_ta": ("20261221", range(1, 11)), "mori": ("20261222", range(1, 11)),
      "otsubo": ("20261222", range(11, 19)), "seguchi": ("20261222", range(101, 109))}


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
    return grid, 1000 * np.interp(grid, tt, x), meta["stimulus"]


data = {s: [] for s in TR}
for s, (date, trials) in TR.items():
    for t in trials:
        g, y, stim = xb(s, date, t); data[s].append((t, y))
blocks = stim["frequency_blocks"]
ylim = {s: 1.05 * max(np.abs(y).max() for _, y in v) for s, v in data.items()}
fig, axes = plt.subplots(11, 4, figsize=(24, 14.5), layout="constrained")
for ax in axes.flat: ax.axis("off")
for j, (s, v) in enumerate(data.items()):
    rows = [(f"No.{t}", y, 1) for t, y in v] + [(f"平均\n(n={len(v)})", np.mean([y for _, y in v], 0), 2)]
    for i, (lab, y, kind) in enumerate(rows):
        ax = axes[i, j]; ax.axis("on")
        ax.plot(g, y, color=m.COL[s], lw=.8 if kind == 1 else 1.8)
        for b in blocks: ax.axvline(b["analysis_interval_s"][0], color="#dce3eb", lw=.6, zorder=0)
        ax.axhline(0, color="#dce3eb", lw=.6); ax.set_xlim(0, g[-1]); ax.set_ylim(-ylim[s], ylim[s])
        ax.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=8, color=m.COL[s], fontweight="bold" if kind == 2 else None)
        ax.tick_params(labelsize=7, labelbottom=(kind == 2)); ax.spines[["top", "right"]].set_visible(False)
        if kind == 2: ax.set_facecolor("#f6f8fa"); ax.set_xlabel("時間 [s]", fontsize=8)
        if i == 0: ax.set_title(f"{s}（縦軸 ±{ylim[s]:.0f} mm）", color=m.COL[s], fontsize=11)
fig.suptitle("x_b 全試行と試行平均（mm、各試行の Mx・Fy に 2 Hz LPF（4次バターワース・ゼロ位相）をかけて算出。縦の薄線＝周波数ブロック開始）", fontsize=13)
plt.rcParams["svg.fonttype"] = "none"
fig.savefig(HERE / "xb_trials_lpf2hz.png", dpi=80); fig.savefig(HERE / "xb_trials_lpf2hz.svg")
for s, v in data.items():
    pd.DataFrame({"time_s": g, **{f"trial{t}": y for t, y in v}, "mean": np.mean([y for _, y in v], 0)}).to_csv(HERE / f"xb_trials_lpf2hz_{s}.csv", index=False, float_format="%.5g")
print({s: len(v) for s, v in data.items()})
