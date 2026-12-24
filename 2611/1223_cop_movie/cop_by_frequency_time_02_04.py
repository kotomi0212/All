"""kai・mura(12/20 単一正弦 0.2 Hz/0.4 Hz 各15周期、試行1-5/6-10)とotsubo(12/20 0.2→0.4 Hz上昇スイープ 試行16-20の各5周期ブロック)の
代表試行のCOP軌跡(ML-AP平面)を周波数別パネルにし、色でブロック内の進行(0=開始,1=終了)を示す。
代表試行=同条件の試行のうち、COP(AP)波形の試行平均からのRMS偏差が最小のもの。COP定義・前処理は cop_movie.py と同じ。"""
from pathlib import Path
import json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.signal import butter, sosfiltfilt
import cop_movie as m
from overlay import SOURCE, source_file

HERE = Path(__file__).resolve().parent
RATE, FS = m.RATE, 50
SINE = "pilot_ap_single_sine_20cm_s_{f}hz_15cycles"
SWEEP = "pilot_ap_0.2_0.4hz_sweep_20cm_s_5cycles_up"
# subject: {freq: (folder-name template, trials, block lookup)}
SPEC = {
    "kai": {0.2: (SINE.format(f=0.2), range(1, 6)), 0.4: (SINE.format(f=0.4), range(6, 11))},
    "mura": {0.2: (SINE.format(f=0.2), range(1, 6)), 0.4: (SINE.format(f=0.4), range(6, 11))},
    "otsubo": {0.2: (SWEEP, range(16, 21)), 0.4: (SWEEP, range(16, 21))},
}


def load(subject, cond, trial, freq):
    folder = SOURCE / f"20261220_{subject}_{cond}_{trial:03}"
    meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))
    assert meta["termination"] == "complete"
    block = next(b for b in meta["stimulus"]["frequency_blocks"] if abs(b["frequency_hz"] - freq) < 1e-9)
    a, e = block["analysis_interval_s"]
    q = pd.read_csv(source_file(folder, "quest.csv")); b = pd.read_csv(source_file(folder, "combalance.csv"))
    qt, el = q.pc_mapped_time_s.to_numpy(), q.stimulus_elapsed_s.to_numpy()
    sl, off = np.polyfit(qt - qt[0], el, 1)
    t = (b.pc_estimated_sample_time_s.to_numpy() - qt[0]) * sl + off
    ob = -float(meta["device_parameters"]["FpAz0"]); fz = b.sensor_Fz_N.to_numpy()
    sigs = [(b.sensor_Mx_Nm - ob * b.sensor_Fy_N).to_numpy() / fz, (b.sensor_My_Nm + ob * b.sensor_Fx_N).to_numpy() / fz]
    tt = np.arange(t[0], t[-1], 1 / RATE); sos = butter(4, 5, fs=RATE, output="sos"); out = []
    for x in sigs:
        xs = sosfiltfilt(sos, np.interp(tt, t, x)); out.append(1000 * (xs - xs[(tt >= -3) & (tt < -1)].mean()))
    grid = np.arange(a, e + 1e-9, 1 / FS)
    return np.interp(grid, tt, out[0]), np.interp(grid, tt, out[1]), (e - a)


fig, axes = plt.subplots(3, 2, figsize=(9, 12.5), layout="constrained")
rows = []
for row, (s, spec) in zip(axes, SPEC.items()):
    data = {}
    for f, (cond, trials) in spec.items():
        loaded = {t: load(s, cond, t, f) for t in trials}
        aps = np.array([v[0] for v in loaded.values()])
        best = list(trials)[int(np.sqrt(((aps - aps.mean(0)) ** 2).mean(1)).argmin())]
        data[f] = (best, *loaded[best]); rows.append(dict(subject=s, frequency_hz=f, trial=best))
    allml = np.concatenate([d[2] for d in data.values()]); allap = np.concatenate([d[1] for d in data.values()])
    cx, cy = (allml.min() + allml.max()) / 2, (allap.min() + allap.max()) / 2; h = .55 * max(np.ptp(allml), np.ptp(allap))
    for ax, (f, (trial, ap, ml, dur)) in zip(row, data.items()):
        pts = np.column_stack([ml, ap]); segs = np.stack([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap="turbo", norm=plt.Normalize(0, 1), linewidths=1.5); lc.set_array(np.linspace(0, 1, len(segs))); ax.add_collection(lc)
        ax.plot(*pts[0], "o", color="k", ms=4); ax.plot(*pts[-1], "s", color="k", ms=4)
        ax.set(xlim=(cx - h, cx + h), ylim=(cy - h, cy + h), aspect="equal")
        ax.set_title(f"{s} {f:g} Hz（試行{trial}, {round(dur * f)}周期）" if s == "otsubo" or True else "", fontsize=10)
        ax.grid(color="#eef1f5"); ax.spines[["top", "right"]].set_visible(False)
        if ax is row[0]: ax.set_ylabel("AP [mm]（上=前）")
        if s == "otsubo": ax.set_xlabel("ML [mm]")
fig.colorbar(lc, ax=axes, shrink=.5, location="right", label="ブロック内の進行（0=開始●、1=終了■）")
fig.suptitle("COP軌跡：kai・mura・otsubo（12/20）0.2 Hz / 0.4 Hz")
fig.savefig(HERE / "cop_by_frequency_time_02_04.png", dpi=130); fig.savefig(HERE / "cop_by_frequency_time_02_04.svg")
pd.DataFrame(rows).to_csv(HERE / "representative_trials_02_04.csv", index=False, encoding="utf-8-sig"); print(pd.DataFrame(rows))
