"""静止立位(12/10)と視覚刺激(スイープ代表試行)を、同じ5 s窓の移動平均で振動中心を描いて並べる(otsubo)。"""
import json, sys
from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1224"))
from sweep_raw_cop_com import raw_signals  # noqa: E402
from sweep_cop_raw import REP, COND, SOURCE  # noqa: E402

SAVED = HERE.parents[1] / "research_sync" / "recordings" / "saved"
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
WIN = 5.0


def load_raw_com(folder):  # quiet_stance_lowpass2.py と同じCOM推定(園部・井上2019)
    n = folder.name
    meta = json.loads((folder / f"{n}_metadata.json").read_text(encoding="utf-8-sig"))
    quest = pd.read_csv(folder / f"{n}_quest.csv")
    bal = pd.read_csv(folder / f"{n}_combalance.csv")
    qpc, fpc = quest.pc_mapped_time_s.to_numpy(), bal.pc_estimated_sample_time_s.to_numpy()
    slope, icpt = np.polyfit(qpc - qpc[0], quest.stimulus_elapsed_s.to_numpy(), 1)
    el = (fpc - qpc[0]) * slope + icpt
    h = meta["participant"]["height_cm"] / 100
    m = meta["weight_estimate"]["body_mass_kg"]
    mb, lb, jb = 0.978 * m, 0.513 * h, 0.0473 * m * h**2
    lever = -float(meta["device_parameters"]["FpAz0"]) + jb / (mb * lb) + 0.039 * h + lb
    com = 1000 * (bal.sensor_Mx_Nm - lever * bal.sensor_Fy_N) / (mb * 9.80665)
    t = np.arange(0, 100, 1 / 90)
    t = t[(t >= el[0]) & (t <= el[-1])]
    return t, np.interp(t, el, com)


def center(t, x, base, rate):
    """ゼロ点調整→2 Hzローパス→WIN秒の移動平均。(low, center)を返す。"""
    x = x - x[base].mean()
    low = sosfiltfilt(butter(4, 2, fs=rate, output="sos"), x)
    w = int(round(WIN * rate))
    return low, np.convolve(low, np.ones(w) / w, mode="same")


folder, = SAVED.glob("20261210_otsubo_100s_rest_*")
tq, xq = load_raw_com(folder)
lq, cq = center(tq, xq, tq < 2, 90)

s = "otsubo"; date, n, _ = REP[s]
t, _, com, stim = raw_signals(SOURCE / f"{date}_{s}_{COND}_{n:03}")
g = np.arange(np.ceil(t[0] * 100), np.floor(t[-1] * 100) + 1) / 100
y = np.interp(g, t, com)
ls_, cs_ = center(g, y, (g >= -3) & (g < -1), 100)
k = (g >= 0) & (g <= stim["duration_s"])
tv, lv, cv = g[k], ls_[k], cs_[k]

fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharey=True, layout="constrained")
for ax, (tt, l, c, ttl, col) in zip(axes, ((tq, lq, cq, "静止立位(12/10)", "#7b5ea7"), (tv, lv, cv, f"視覚刺激(スイープ代表試行 {n}試行目)", "#176a78"))):
    ax.plot(tt, l, lw=.9, color="#8ba2b1", label="COM(AP) 2 Hzローパス")
    ax.plot(tt, c, lw=2.4, color="#d7191c", label=f"{WIN:g} s移動平均(振動中心)")
    ax.axhline(0, color="#637280", lw=.5)
    ax.set_title(f"{ttl}   中心のRMS {c[int(WIN*100):-int(WIN*100)].std():.2f} mm" if False else ttl)
    ax.set(ylabel="COM変位(AP) [mm]", xlim=(0, 130)); ax.grid(alpha=.3); ax.legend(loc="upper right", fontsize=8)
for b in stim["frequency_blocks"]:
    a, e = b["analysis_interval_s"]
    axes[1].axvspan(a, e, color="#f3f5f8", zorder=0)
    axes[1].text((a + e) / 2, .98, f"{b['frequency_hz']:g} Hz", transform=axes[1].get_xaxis_transform(), ha="center", va="top", fontsize=8, color="#176a78")
axes[1].set_xlabel("時間 [s]")
fig.suptitle(f"振動中心(同じ{WIN:g} s窓の移動平均)  静止立位 vs 視覚刺激 (otsubo)", fontsize=13)
for e in ("png", "svg"):
    fig.savefig(HERE / f"center_quiet_vs_sweep.{e}", dpi=160)

def stats(tt, c, r):
    m = (tt >= tt[0] + WIN) & (tt <= tt[-1] - WIN)
    v = np.gradient(c, 1 / r)
    return c[m].std(), np.abs(v[m]).mean(), c[m].max() - c[m].min()
for name, (tt, c, r) in (("静止立位", (tq, cq, 90)), ("視覚刺激", (tv, cv, 100))):
    sd, sp, pp = stats(tt, c, r)
    print(f"{name}: 中心のSD {sd:.2f} mm, 平均速さ {sp:.2f} mm/s, 範囲 {pp:.1f} mm")
