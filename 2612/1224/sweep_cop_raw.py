"""本実験(0.1->0.5 Hz上昇スイープ)の代表1試行のCOP(AP)変位の生波形(フィルタなし、-3〜-1 sの平均を引くのみ): suzuki_ta・otsubo."""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ALL = HERE.parents[1]
for d in ("1222_suzuki_mori_bode", "1220_otsubo_sweep", "261130"):
    sys.path.insert(0, str(ALL / "2611" / d))
from overlay import SOURCE, source_file  # noqa: E402

plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
COND = "pilot_ap_0.1_0.5hz_sweep_20cm_s_5cycles_up"
REP = {"suzuki_ta": ("20261221", 2, "#176a78"), "otsubo": ("20261222", 13, "#7b5ea7")}  # representative_trials.csv


def cop_raw(folder):
    """COP(AP)=(Mx-origin_below*Fy)/Fz [mm]。cop_lpf2hz.pyと同じ定義・時刻合わせでLPFなし。"""
    meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))
    q = pd.read_csv(source_file(folder, "quest.csv"))
    b = pd.read_csv(source_file(folder, "combalance.csv"))
    qt, el = q.pc_mapped_time_s.to_numpy(), q.stimulus_elapsed_s.to_numpy()
    sl, off = np.polyfit(qt - qt[0], el, 1)
    t = (b.pc_estimated_sample_time_s.to_numpy() - qt[0]) * sl + off
    ob = -float(meta["device_parameters"]["FpAz0"])
    x = 1000 * ((b.sensor_Mx_Nm - ob * b.sensor_Fy_N) / b.sensor_Fz_N).to_numpy()
    x = x - x[(t >= -3) & (t < -1)].mean()
    return t, x, meta["stimulus"]


if __name__ == "__main__":
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), layout="constrained")
    for ax, (s, (date, n, col)) in zip(axes, REP.items()):
        t, x, stim = cop_raw(SOURCE / f"{date}_{s}_{COND}_{n:03}")
        end = stim["duration_s"]
        k = (t >= -3) & (t <= end)
        ax.plot(t[k], x[k], lw=.8, color=col)
        for blk in stim["frequency_blocks"]:
            ax.axvline(blk["analysis_interval_s"][0], color="#dce3eb", lw=.7, zorder=0)
        ax.axhline(0, color="#637280", lw=.6)
        ax.set(title=f"{s}(試行{n}, {date[4:6]}/{date[6:]})", xlabel="刺激開始からの時間 [s]",
               ylabel="COP変位(AP) [mm]", xlim=(-3, end))
        ax.grid(alpha=.3)
    fig.suptitle("0.1→0.5 Hz上昇スイープ 代表1試行のCOP変位(AP)の生波形(-3〜-1 sの平均を除去のみ)", fontsize=13)
    for ext in ("png", "svg"):
        fig.savefig(HERE / f"sweep_cop_raw.{ext}", dpi=160)
