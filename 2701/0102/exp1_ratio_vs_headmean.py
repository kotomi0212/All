import matplotlib; matplotlib.rcParams["svg.fonttype"] = "none"
"""実験1: 空間固定の各試行(5本) / 映像固定5試行の幾何平均 = R_i(f)。前処理: 0.05 Hz以下ドリフト除去, 100 s ハン窓FFT, 1/3オクターブ帯域RMS。
記述用(映像固定側のばらつきは無視するので検定には使わない)。下段=R_i<1 の試行数。"""
import sys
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
cen = np.round(np.arange(.06, 1.0001, .01), 2)
def bands(x):
    x = x - x.mean(); y = x - sosfiltfilt(SOS, x); w = np.hanning(len(y)); f = np.fft.rfftfreq(len(y), 1 / FS); a = np.abs(np.fft.rfft(y * w)) * 2 / w.sum()
    return np.array([np.sqrt(np.mean(a[(f >= c * 2 ** (-1 / 6)) & (f <= c * 2 ** (1 / 6))] ** 2)) for c in cen])
H = np.array([bands(C.load("kishi", n, k)) for n, k in HL]); W = np.array([bands(C.load("kishi", n, k)) for n, k in WL])
Hm = np.exp(np.log(H).mean(0)); R = W / Hm; cnt = (R < 1).sum(0); Rg = np.exp(np.log(R).mean(0))
pd.DataFrame(dict(freq_hz=cen, **{f"R_{n}": R[i] for i, (n, _) in enumerate(WL)}, R_geomean=Rg, n_below1=cnt)).to_csv(HERE / "exp1_ratio_vs_headmean.csv", index=False)
def runs(m):
    out = []; i = 0
    while i < len(m):
        if m[i]:
            j = i
            while j + 1 < len(m) and m[j + 1]: j += 1
            out.append((float(cen[i]), float(cen[j]))); i = j + 1
        else: i += 1
    return out
print("5/5試行が R<1 の帯域:", runs(cnt == 5) or "なし"); print("≥4/5 が R<1 の帯域:", runs(cnt >= 4))
fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
for i, (n, _) in enumerate(WL): ax[0].plot(cen, R[i], lw=.9, alpha=.7, label=f"空間固定 試行{n}")
ax[0].plot(cen, Rg, c="k", lw=2.2, label="幾何平均"); ax[0].axhline(1, c="red", ls="--", lw=1.2)
ax[0].set_ylim(0, 2.5); ax[0].set_ylabel("R_i(f) = 空間固定の各試行 / 映像固定5試行の幾何平均"); ax[0].legend(fontsize=8, ncol=3, loc="upper right")
ax[1].step(cen, cnt, where="mid", c="tab:green", lw=1.8); ax[1].set_ylim(0, 5.3); ax[1].set_yticks(range(6)); ax[1].set_ylabel("R<1 の試行数(5本中)")
for lo, hi in runs(cnt == 5):
    for a in ax: a.axvspan(lo, hi, color="red", alpha=.18)
ax[1].set_xlabel("周波数 [Hz]"); ax[0].set_xlim(0, 1)
for a in ax: a.grid(alpha=.3)
ax[0].set_title("実験1 kishi 12/30: 映像固定を平均化した基準に対する空間固定各試行の振幅比(赤帯=5/5試行がR<1)", fontsize=10)
plt.tight_layout(); plt.savefig(HERE / "exp1_ratio_vs_headmean.png", dpi=140); plt.savefig(HERE / "exp1_ratio_vs_headmean.svg", format="svg")
