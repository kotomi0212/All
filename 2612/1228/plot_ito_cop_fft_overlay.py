"""ito COP前後方向: 1回目(109-112)と2回目(113-116)を条件ごとに重ねる"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
OUT = Path(__file__).parent
SAVED = Path(__file__).resolve().parents[2] / "research_sync/recordings/saved"
FS = 100.0
C1, C2 = "#1f5fa8", "#e0301e"  # 1回目=青, 2回目=赤
# (条件名, 色, 1回目タグ, 2回目タグ)
CASES = [("静止立位(映像なし)", "#555555", ("111", "force_only_111"), ("113", "force_only_113")),
         ("パススルー", "#2a8a4a", ("112", "force_only_112"), ("114", "force_only_114")),
         ("白壁 head-locked", "#d9650b", ("109", "white_head_locked_109"), ("116", "white_head_locked_116")),
         ("白壁 world-locked", "#1f5fa8", ("110", "white_world_locked_110"), ("115", "white_world_locked_115"))]

def load(tag):
    d = SAVED / f"20261228_ito_100s_{tag}"
    c = pd.read_csv(next(d.glob("*combalance.csv")))
    if "force_only" in tag:
        s = pd.read_csv(next(d.glob("*standing_100s.csv")))
        c = c[c.sample_index.isin(s.sample_index)]
    else:
        q = pd.read_csv(next(d.glob("*quest.csv")))
        t0, t1 = q.pc_mapped_time_s.iloc[0], q.pc_mapped_time_s.iloc[-1]
        c = c[(c.pc_estimated_sample_time_s >= t0) & (c.pc_estimated_sample_time_s <= t1)]
    cop = -c.sensor_Mx_Nm.to_numpy() / c.sensor_Fz_N.to_numpy() * 1000
    return cop - cop.mean()

def spec(x):
    w = np.hanning(len(x))
    return np.fft.rfftfreq(len(x), 1/FS), np.abs(np.fft.rfft(x * w)) * 2 / w.sum()

if __name__ == "__main__":
    fig, ax = plt.subplots(2, 4, figsize=(18, 8), sharey="row")
    for j, (name, col, a, b) in enumerate(CASES):
        for (num, tag), ls, lab in ((a, "-", "1回目"), (b, "-", "2回目")):
            x = load(tag); t = np.arange(len(x)) / FS
            kw = dict(color=C1 if lab == "1回目" else C2, lw=1, alpha=.9)
            ax[0, j].plot(t, x, label=f"{lab} ({num})", **kw)
            f, amp = spec(x); ax[1, j].plot(f, amp, label=f"{lab} ({num})", **kw)
            k = np.argmax(amp[1:]) + 1
            print(f"{name} {lab}({num}): n={len(x)} SD={x.std():.2f} mm, ピーク {f[k]:.2f} Hz ({amp[k]:.2f} mm)")
        ax[0, j].set_title(name, fontsize=13)
        ax[0, j].set(xlabel="時間 [s]", ylim=(-14, 14)); ax[1, j].set(xlim=(0, 2), xlabel="周波数 [Hz]")
        ax[0, j].legend(fontsize=9, loc="upper right"); ax[1, j].legend(fontsize=9)
        for r in range(2): ax[r, j].grid(alpha=.3)
    ax[0, 0].set_ylabel("COP前後方向 [mm](平均除去)"); ax[1, 0].set_ylabel("振幅 [mm](ハニング窓FFT)")
    fig.suptitle("ito  COP前後方向  1回目と2回目の重ね合わせ", fontsize=15)
    fig.tight_layout(); fig.savefig(OUT / "ito_cop_ap_fft_overlay.png", dpi=150)
