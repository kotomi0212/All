"""各被験者の試行平均COP(AP)と、床反力計から求めた重心(COM)変位の試行平均を並べる。
COM変位 = (Mx - c*Fy)/(m_b g)、c = -FpAz0 + J_b/(m_b l_b) + 0.039 h + l_b（2611/261130 read_signals と同じ式）
  m_b=0.978*体重, l_b=0.513*身長, J_b=0.0473*体重*身長^2。
時刻合わせ・基準(-3〜-1 s平均を0)・5 Hz LPF・25fps補間は cop_movie.py のCOPと同じ。"""
from pathlib import Path
import json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
import cop_movie as m
from overlay import SOURCE, source_file
from cop_movie import RATE, FPS

HERE = Path(__file__).resolve().parent
TR = {"suzuki_ta": ("20261221", range(1, 11)), "mori": ("20261222", range(1, 11)),
      "otsubo": ("20261222", range(11, 19)), "seguchi": ("20261222", range(101, 109))}


def com_trial(s, date, t):
    folder = SOURCE / f"{date}_{s}_{m.CONDITION.removeprefix('study_')}_{t:03}"
    meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))
    assert meta["termination"] == "complete"
    dur = meta["stimulus"]["duration_s"]
    q = pd.read_csv(source_file(folder, "quest.csv")); b = pd.read_csv(source_file(folder, "combalance.csv"))
    qt, el = q.pc_mapped_time_s.to_numpy(), q.stimulus_elapsed_s.to_numpy()
    sl, off = np.polyfit(qt - qt[0], el, 1); tc = (b.pc_estimated_sample_time_s.to_numpy() - qt[0]) * sl + off
    mass = meta["weight_estimate"]["body_mass_kg"]; h = meta["participant"]["height_cm"] / 100
    mb, lb, jb = .978 * mass, .513 * h, .0473 * mass * h ** 2
    c = -float(meta["device_parameters"]["FpAz0"]) + jb / (mb * lb) + .039 * h + lb
    com = ((b.sensor_Mx_Nm - c * b.sensor_Fy_N) / (mb * 9.80665)).to_numpy()
    tt = np.arange(tc[0], tc[-1], 1 / RATE); xs = sosfiltfilt(butter(4, 5, fs=RATE, output="sos"), np.interp(tt, tc, com))
    xs = xs - xs[(tt >= -3) & (tt < -1)].mean()
    grid = np.arange(0, dur + 1e-9, 1 / FPS)
    return grid, 1000 * np.interp(grid, tt, xs), dur


res = {}
for s, (date, trials) in TR.items():
    g, coms, aps = None, [], []
    for t in trials:
        g, com, dur = com_trial(s, date, t); coms.append(com)
        aps.append(m.cop_signals(s, date, t, dur)[1])
    res[s] = (g, np.mean(aps, 0), np.mean(coms, 0), len(coms))
    pd.DataFrame(dict(time_s=g, cop_ap_mean_mm=res[s][1], com_mean_mm=res[s][2])).to_csv(
        HERE / f"mean_cop_com_{s}.csv", index=False, float_format="%.5g")
blocks = json.loads(source_file(SOURCE / f"20261222_mori_{m.CONDITION.removeprefix('study_')}_001", "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]["frequency_blocks"]
fig, axes = plt.subplots(2, 4, figsize=(24, 6.5), layout="constrained", sharex=True)
for j, (s, (g, cop, com, n)) in enumerate(res.items()):
    lim = 1.1 * max(np.abs(cop).max(), np.abs(com).max())
    for i, (y, lab) in enumerate([(cop, "平均COP(AP) [mm]"), (com, "平均COM変位 [mm]")]):
        ax = axes[i, j]; ax.plot(g, y, color=m.COL[s], lw=1.6); ax.set_ylim(-lim, lim); ax.set_ylabel(lab, fontsize=9)
    axes[1, j].set_xlabel("時間 [s]")
    axes[0, j].set_title(f"{s}（n={n}、縦軸 ±{lim:.0f} mm）", color=m.COL[s])
    for ax in axes[:, j]:
        for b in blocks: ax.axvline(b["analysis_interval_s"][0], color="#dce3eb", lw=.6, zorder=0)
        ax.axhline(0, color="#dce3eb", lw=.6); ax.set_xlim(0, g[-1]); ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("試行平均のCOP(AP)(上)と床反力計から求めた重心変位(下)（mm、前が正。縦の薄線＝周波数ブロック開始）", fontsize=13)
fig.savefig(HERE / "mean_cop_com.png", dpi=80)
for s, (g, cop, com, n) in res.items():
    print(s, "std COP/COM", round(cop.std(), 2), round(com.std(), 2), "corr", round(np.corrcoef(cop, com)[0, 1], 3))
