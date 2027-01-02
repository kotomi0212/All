import matplotlib; matplotlib.rcParams["svg.fonttype"] = "none"
"""実験1: 空間固定5試行 × 映像固定5試行 の全25ペアで、周波数ごとに (空間固定RMS < 映像固定RMS) となる割合。
100% = 空間固定のどの試行も、映像固定のどの試行より小さい(完全分離)。前処理: 0.05 Hz以下ドリフト除去, 100 s ハン窓FFT, 1/3オクターブ帯域RMS。"""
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
frac = (W[:, None, :] < H[None, :, :]).mean(axis=(0, 1))           # 25ペア中の割合
sep = W.max(0) < H.min(0)                                          # 完全分離
worse = W.min(0) > H.max(0)
# 各試行を頭部固定の平均と比べた場合に、空間固定5試行すべてが下回る帯域
allbelow = (W < H.mean(0)).all(0)
pd.DataFrame(dict(freq_hz=cen, frac_pairs_world_lt_head=frac, complete_separation=sep, world_all_below_head_mean=allbelow)).to_csv(HERE / "exp1_pairs.csv", index=False)
def runs(m):
    out = []; i = 0
    while i < len(m):
        if m[i]:
            j = i
            while j + 1 < len(m) and m[j + 1]: j += 1
            out.append((cen[i], cen[j])); i = j + 1
        else: i += 1
    return out
print("完全分離(空間固定の最大 < 映像固定の最小)の帯域:", runs(sep) or "なし")
print("空間固定5試行すべてが映像固定5試行の平均を下回る帯域:", runs(allbelow) or "なし")
print("25ペア中 ≥80%で空間<映像:", runs(frac >= .8) or "なし")
print("割合の最大 %.0f%% @ %.2f Hz" % (100 * frac.max(), cen[frac.argmax()]))
fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax[0].plot(cen, frac * 100, c="tab:green", lw=2); ax[0].axhline(50, c="gray", lw=.8); ax[0].axhline(100, c="red", ls="--", lw=1)
ax[0].set_ylabel("空間固定 < 映像固定 のペア割合 [%]\n(全25ペア)"); ax[0].set_ylim(0, 105)
for lo, hi in runs(sep): ax[0].axvspan(lo, hi, color="red", alpha=.2)
for t in range(5): ax[1].plot(cen, W[t] / H.mean(0), c="tab:green", lw=.8, alpha=.7, label="空間固定の各試行 / 映像固定5試行平均" if t == 0 else None)
ax[1].axhline(1, c="red", ls="--", lw=1); ax[1].set_ylabel("各試行の比"); ax[1].set_xlabel("周波数 [Hz]"); ax[1].set_ylim(0, 3); ax[1].set_xlim(0, 1); ax[1].legend(fontsize=8)
for a in ax: a.grid(alpha=.3)
ax[0].set_title("実験1 kishi 12/30: 空間固定5試行 vs 映像固定5試行(全25ペア)で空間固定が小さい割合(赤帯=完全分離)", fontsize=10)
plt.tight_layout(); plt.savefig(HERE / "exp1_pairs.png", dpi=140); plt.savefig(HERE / "exp1_pairs.svg", format="svg")
