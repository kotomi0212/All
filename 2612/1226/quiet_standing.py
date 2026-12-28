"""静止立位(刺激なし100 s)のCOP APの波形とスペクトル。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, matplotlib.pyplot as plt
from scipy.signal import welch, detrend
import dotroom_cop as m

SUBJ = [("kishi", "20261129", 1), ("mura", "20261129", 1), ("onishi", "20261129", 1), ("iwamoto", "20261208", 8), ("kamiya", "20261210", 5), ("otsubo", "20261210", 6)]
D = {}
for s, date, n in SUBJ:
    d = m.load(s, date, "100s_rest", n)
    if d: D[s] = m.stim_part(d)
fig, ax = plt.subplots(3, len(D), figsize=(3.6 * len(D), 9.6), squeeze=False)
for j, (s, d) in enumerate(D.items()):
    ax[0, j].plot(d["t"], d["ap_unf"], c="#9bbcc4", lw=.5); ax[0, j].plot(d["t"], d["ap2"], c="#1b2f5a", lw=.9)
    ax[0, j].set_title(s, loc="left", fontsize=11, color="#176a78", weight="bold"); ax[0, j].set_xlim(0, 100); ax[0, j].set_ylim(-45, 45)
    ax[0, j].set_xlabel("時間 [s]"); ax[0, j].axhline(0, c="#ccc", lw=.5)
    x = d["ap_unf"] - d["ap_unf"].mean()
    f, p = welch(x, 100, window="hann", nperseg=2000, noverlap=1000, detrend="linear")   # 20 s窓, 0.05 Hz刻み
    ax[1, j].loglog(f[1:], p[1:], c="#d44c17", lw=1); ax[1, j].set_xlim(.05, 10); ax[1, j].set_ylim(1e-5, 1e2)
    for v in (.5, 2): ax[1, j].axvline(v, c="#888", ls=":", lw=.8)
    ax[1, j].set_xlabel("周波数 [Hz]")
    f2, a2 = m.fft_amp(d["ap_unf"]); ax[2, j].plot(f2, a2, c="#d44c17", lw=.9); ax[2, j].set_xlim(0, 2); ax[2, j].set_ylim(0, 2.2); ax[2, j].set_xlabel("周波数 [Hz]")
ax[0, 0].set_ylabel("COP AP [mm]\n薄=生波形, 濃=2 Hz LPF"); ax[1, 0].set_ylabel("パワースペクトル密度 [mm²/Hz]\n(両対数, Welch 20 s窓)"); ax[2, 0].set_ylabel("振幅 [mm]\n(線形, Hann+ゼロ詰めFFT)")
fig.suptitle("静止立位 100 s（刺激なし, 近接格子/廊下の静止試行）の COP AP と周波数解析", x=.01, ha="left", fontsize=13)
fig.text(.01, .005, "原点=開始直前1 s平均。点線=0.5 Hz, 2 Hz（先行研究でCOG的な低周波/姿勢安定化の成分を分ける目安とされる帯域）。生波形(LPFなし)のスペクトル。", fontsize=8, color="#666")
fig.tight_layout(rect=(0, .02, 1, .96)); m.save(fig, m.HERE / "quiet_standing_cop.png", 130)
