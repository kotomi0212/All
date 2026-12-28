"""ito 100秒計測のCOP前後方向の時系列とFFT(112:パススルー, 111:静止立位, 109:head-locked, 110:world-locked)"""
import glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
OUT = Path(__file__).parent
SAVED = Path(__file__).resolve().parents[2] / "research_sync/recordings/saved"
FS = 100.0
CASES = [("112", "force_only_112", "パススルー", "#2a8a4a"),
         ("111", "force_only_111", "静止立位", "#555555"),
         ("109", "white_head_locked_109", "白壁 head-locked", "#d9650b"),
         ("110", "white_world_locked_110", "白壁 world-locked", "#1f5fa8")]

def load(tag):
    d = SAVED / f"20261228_ito_100s_{tag}"
    c = pd.read_csv(next(d.glob("*combalance.csv")))
    if "force_only" in tag:     # 100秒の静止立位区間
        s = pd.read_csv(next(d.glob("*standing_100s.csv")))
        c = c[c.sample_index.isin(s.sample_index)]
    else:                       # Quest刺激区間(pc_mapped_time)に合わせる
        q = pd.read_csv(next(d.glob("*quest.csv")))
        t0, t1 = q.pc_mapped_time_s.iloc[0], q.pc_mapped_time_s.iloc[-1]
        c = c[(c.pc_estimated_sample_time_s >= t0) & (c.pc_estimated_sample_time_s <= t1)]
    # AP = Fy方向, COP_AP = -Mx/Fz (プレート上面オフセット無視)
    cop = -c.sensor_Mx_Nm.to_numpy() / c.sensor_Fz_N.to_numpy() * 1000
    return cop - cop.mean()

fig, ax = plt.subplots(2, 1, figsize=(11, 8))
for num, tag, label, col in CASES:
    x = load(tag); t = np.arange(len(x)) / FS
    ax[0].plot(t, x, color=col, lw=.8, label=f"{label} ({num})")
    n = len(x); w = np.hanning(n)
    amp = np.abs(np.fft.rfft(x * w)) * 2 / w.sum(); f = np.fft.rfftfreq(n, 1/FS)
    ax[1].plot(f, amp, color=col, lw=1, label=label)
    k = np.argmax(amp[1:]) + 1
    print(f"{num} {label}: n={n} SD={x.std():.2f} mm, 最大ピーク {f[k]:.2f} Hz ({amp[k]:.2f} mm)")
ax[0].set(xlabel="時間 [s]", ylabel="COP前後方向 [mm](平均除去)", ylim=(-14, 14))
fig.suptitle("ito  COP前後方向", fontsize=14)
ax[0].legend(ncol=4, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
ax[1].set(xlim=(0, 2), xlabel="周波数 [Hz]", ylabel="振幅 [mm]", title="COP前後方向のFFT(ハニング窓)")
ax[1].legend(fontsize=9)
for a in ax: a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "ito_cop_ap_fft.png", dpi=150)
