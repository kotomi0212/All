"""視覚刺激(スイープ)の全試行で同じステップを実行する(suzuki_ta・mori・otsubo・seguchi・kai)。
各試行: COM(AP)推定 → 刺激前-3〜-1 sでゼロ点 → 2 Hzローパス(4次ゼロ位相)・0.05 Hzトレンド → トレンド除去
        → (図には刺激周波数成分は重ねない。振幅・位相のみamplitudes.csvに記録)。灰色の帯=各周波数ブロックの区間。
出力(visual_all/): グループごとに「trend」「detrended」の2図(試行を縦に並べる)と amplitudes.csv(試行×ブロックの成分振幅・位相)。"""
import json
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sweep_raw_cop_com import raw_signals  # noqa: E402
from sweep_cop_raw import SOURCE, HERE, source_file  # noqa: E402

OUT = HERE / "visual_all"
RATE = 100
lp = butter(4, 2, fs=RATE, output="sos")
tr = butter(4, 0.05, fs=RATE, output="sos")
COLORS = {"suzuki_ta": "#176a78", "mori": "#d44c17", "otsubo": "#7b5ea7", "seguchi": "#555555", "kai": "#2a7f3e"}


def trials():
    groups = {}
    for p in sorted(SOURCE.iterdir()):
        m = re.match(r"(\d{8})_(\w+?)_(pilot_ap_[\d.]+_[\d.]+hz_sweep_20cm_s_5cycles_up)_(\d+)$", p.name)
        if m:
            groups.setdefault((m[2], m[1], m[3]), []).append((int(m[4]), p))
    return groups


def process(folder):
    t, _, com, stim = raw_signals(folder)
    grid = np.arange(np.ceil(t[0] * RATE), np.floor(t[-1] * RATE) + 1) / RATE
    y = np.interp(grid, t, com)
    base = (grid >= -3) & (grid < -1)
    if base.sum() < 100:
        raise ValueError("刺激前の静止区間が足りない")
    y = y - y[base].mean()
    low, trend = sosfiltfilt(lp, y), sosfiltfilt(tr, y, padlen=len(y) - 1)
    k = (grid >= 0) & (grid <= stim["duration_s"])
    return grid[k], y[k], low[k], trend[k], stim


def components(t, sig, blocks, baseline):
    out = []
    for b in blocks:
        f = b["frequency_hz"]; a, e = b["analysis_interval_s"]
        k = (t >= a) & (t <= e); tk = t[k] - a
        cols = [np.ones(k.sum()), tk - tk.mean()] if baseline else [np.ones(k.sum())]
        A = np.column_stack(cols + [np.sin(2 * np.pi * f * tk), np.cos(2 * np.pi * f * tk)])
        c, *_ = np.linalg.lstsq(A, sig[k], rcond=None)
        fit = A @ c if baseline else A[:, -2:] @ c[-2:]
        out.append(dict(f=f, a=a, e=e, t=t[k], fit=fit, amp=float(np.hypot(c[-2], c[-1])),
                        phase_deg=float(np.degrees(np.arctan2(c[-1], c[-2])))))  # 成分 = amp*sin(2πf(t-a)+phase)
    return out


rows = []
for (subj, date, cond), items in trials().items():
    done = []
    for n, folder in items:
        try:
            meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))
            if meta["termination"] != "complete":
                print("skip(未完了)", folder.name); continue
            done.append((n, process(folder)))
        except Exception as ex:
            print("skip", folder.name, ex)
    if not done:
        continue
    tag = f"{subj}_{date}_{cond.split('_')[2]}Hz"
    for kind in ("trend", "detrended"):
        fig, axes = plt.subplots(len(done), 1, figsize=(13, 2.5 * len(done) + 1), sharex=True, sharey=True, layout="constrained")
        axes = np.atleast_1d(axes)
        for ax, (n, (t, raw, low, trend, stim)) in zip(axes, done):
            blocks = stim["frequency_blocks"]
            if kind == "trend":
                ax.plot(t, raw, lw=.5, color="#8ba2b1"); ax.plot(t, low, lw=1, color="#bc641c"); ax.plot(t, trend, lw=1.6, color="#123c6d")
                comps = components(t, low, blocks, True)
            else:
                d = low - trend
                ax.plot(t, d, lw=1, color=COLORS[subj]); ax.axhline(0, color="#637280", lw=.6)
                comps = components(t, d, blocks, False)
            for c in comps:
                ax.axvspan(c["a"], c["e"], color="#f3f5f8", zorder=0)
                if kind == "trend":
                    rows.append(dict(subject=subj, date=date, condition=cond, trial=n, frequency_hz=c["f"],
                                     amplitude_mm=c["amp"], phase_deg=c["phase_deg"]))
            ax.set_ylabel(f"試行{n}\nCOM(AP) [mm]", fontsize=9)
            ax.grid(alpha=.3)
        axes[0].text(.995, .97, "灰:生  橙:2 Hzローパス  紺:0.05 Hzトレンド" if kind == "trend"
                     else "2 Hzローパス−0.05 Hzトレンド", transform=axes[0].transAxes, ha="right", va="top", fontsize=8)
        axes[0].set_xlim(0, done[0][1][0][-1])
        axes[-1].set_xlabel("刺激開始からの時間 [s]")
        fig.suptitle(f"{subj} {date[4:6]}/{date[6:]} {cond.split('_')[2]} Hz上昇スイープ  全{len(done)}試行  COM(AP) "
                     + ("生・2 Hzローパス・トレンド(刺激前でゼロ点)" if kind == "trend" else "トレンド除去"), fontsize=12)
        fig.savefig(OUT / f"{tag}_{kind}.png", dpi=110)
        plt.close(fig)
    print("done", tag, [n for n, _ in done])
pd.DataFrame(rows).to_csv(OUT / "amplitudes.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
