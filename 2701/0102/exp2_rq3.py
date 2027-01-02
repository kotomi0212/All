import matplotlib; matplotlib.rcParams["svg.fonttype"] = "none"
"""RQ3: Ω1(実験1でR<1の帯域) と Ω2(実験2でコヒーレンス有意=0.10-0.25 Hz) は一致するか。kishi 12/30。
Ω2 は実験2の結果から決めた(実験1のデータは使っていない)ので、実験1のデータで「Ω2の中でRが小さいか」を検定できる。
検定A: Ω2(0.10-0.25 Hz)内で 空間固定 < 映像固定 か。検定B: Ω2内の log比 が Ω2外(0.25-1.0 Hz)の log比 より小さいか(差の差)。
どちらも試行ごとの log(帯域RMS)、5対5の全252通り並べ替え(片側)。前処理: 0.05 Hz以下ドリフト除去, 100 s ハン窓FFT。"""
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; ALL = HERE.parents[1]
sys.path.insert(0, str(ALL / "2612/1228"))
import plot_ito_mura_cop_overlay as C
C.DATE["kishi"] = "20261230"
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
FS = 100.0; SOS = butter(4, .05, btype="low", fs=FS, output="sos")
HL = [(n, "dots_head_locked") for n in ("002", "003", "006", "007", "010")]; WL = [(n, "dots_world_locked") for n in ("001", "004", "005", "008", "009")]
def brms(x, lo, hi):
    x = x - x.mean(); y = x - sosfiltfilt(SOS, x); w = np.hanning(len(y)); f = np.fft.rfftfreq(len(y), 1 / FS); a = np.abs(np.fft.rfft(y * w)) * 2 / w.sum(); m = (f >= lo) & (f < hi)
    return np.log(np.sqrt(np.mean(a[m] ** 2)))
IN, OUT = (.10, .25), (.25, 1.0)
X = {k: np.array([[brms(C.load("kishi", n, kd), *b) for b in (IN, OUT)] for n, kd in L]) for k, L in (("head", HL), ("world", WL))}   # 列0=Ω2内, 列1=外
V = np.vstack([X["world"], X["head"]]); combs = list(itertools.combinations(range(10), 5))
def stat(idx, mode):
    a, b = V[list(idx)], V[np.setdiff1d(np.arange(10), list(idx))]
    d = a.mean(0) - b.mean(0)            # 列ごとの log比 (世界-頭部)
    return d[0] if mode == "A" else d[0] - d[1]
for mode, nm in (("A", "A: Ω2内で 空間固定<映像固定"), ("B", "B: Ω2内のlog比 < Ω2外のlog比")):
    obs = stat(range(5), mode); null = np.array([stat(ix, mode) for ix in combs]); p = np.mean(null <= obs + 1e-12)
    extra = f"  (Ω2内の比 {np.exp(obs):.2f})" if mode == "A" else f"  (内の比 {np.exp(stat(range(5),'A')):.2f} / 外の比 {np.exp(stat(range(5),'A')-obs):.2f})"
    print(f"検定{nm}: 片側 p={p:.3f}{extra}")
# 図: R(f) と FRFゲイン
R = pd.read_csv(HERE / "exp1_ratio_cluster.csv"); F = pd.read_csv(HERE / "exp2_frf.csv")
fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
ax[0].fill_between(R.freq_hz, R.R_lo95, R.R_hi95, color="tab:green", alpha=.2, label="95%区間"); ax[0].plot(R.freq_hz, R.R, c="tab:green", lw=2, label="R(f)=空間固定/映像固定(5試行ずつ)")
ax[0].axhline(1, c="red", ls="--", lw=1); ax[0].set_ylim(0, 2); ax[0].set_ylabel("振幅比 R(f)"); ax[0].legend(fontsize=8, loc="upper right")
ax[1].fill_between(F.freq_hz, F.gain_lo95, F.gain_hi95, color="k", alpha=.15); ax[1].plot(F.freq_hz, F.gain_mm_per_mps, "k", lw=2, label="ゲイン |H_vis|(95%区間: 試行ブートストラップ)")
ax[1].set_ylabel("ゲイン [mm/(m/s)]"); ax[1].set_ylim(bottom=0); ax[1].set_xlabel("周波数 [Hz]"); ax[1].legend(fontsize=8)
for a in ax: a.axvspan(*IN, color="orange", alpha=.2); a.grid(alpha=.3); a.set_xlim(.05, 1.0)
ax[0].set_title("RQ3: 実験1のR(f)と実験2のゲイン線図(橙=Ω2: コヒーレンス有意帯 0.10–0.25 Hz)  kishi 12/30", fontsize=10)
plt.tight_layout(); plt.savefig(HERE / "exp2_rq3.png", dpi=140); plt.savefig(HERE / "exp2_rq3.svg", format="svg")
