import matplotlib; matplotlib.rcParams["svg.fonttype"] = "none"
"""実験1 代表試行(映像固定006, 空間固定004)の振幅比 R(f)=空間固定/映像固定。ドリフト(0.05 Hz以下)除去後, 100 s ハン窓FFT振幅。
R(f) は1/3オクターブ幅の帯域RMS(中心 0.06-1.0 Hz, 0.01 Hz刻み)の比。水平線 R=1 が境界(R<1 で空間固定のほうが小さい)。"""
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
def spec(x):
    x = x - x.mean(); y = x - sosfiltfilt(SOS, x); w = np.hanning(len(y))
    return np.fft.rfftfreq(len(y), 1 / FS), np.abs(np.fft.rfft(y * w)) * 2 / w.sum()
cen = np.round(np.arange(.06, 1.0001, .01), 2)
def band(f, a): return np.array([np.sqrt(np.mean(a[(f >= c * 2 ** (-1 / 6)) & (f <= c * 2 ** (1 / 6))] ** 2)) for c in cen])
f, ah = spec(C.load("kishi", "006", "dots_head_locked")); _, aw = spec(C.load("kishi", "004", "dots_world_locked"))
bh, bw = band(f, ah), band(f, aw); R = bw / bh
pd.DataFrame(dict(freq_hz=cen, head_006_mm=bh, world_004_mm=bw, R=R)).to_csv(HERE / "exp1_ratio_representative.csv", index=False)
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.plot(cen, R, c="tab:green", lw=2, label="R(f) = 空間固定(試行004) / 映像固定(試行006)")
ax.axhline(1, c="red", ls="--", lw=1.2, label="R = 1(差なし)"); ax.fill_between(cen, R, 1, where=R < 1, color="tab:green", alpha=.15)
ax.set_xlim(0, 1); ax.set_ylim(0, 3); ax.set_xlabel("周波数 [Hz]"); ax.set_ylabel("振幅比 R(f)"); ax.grid(alpha=.3); ax.legend(fontsize=9, loc="upper right")
ax.set_title("実験1 代表試行の振幅比 R(f)(COP前後, ドリフト除去後, 1/3オクターブ帯域RMS)  R<1 で空間固定が小さい", fontsize=10)
plt.tight_layout(); plt.savefig(HERE / "exp1_ratio_representative.png", dpi=140); plt.savefig(HERE / "exp1_ratio_representative.svg", format="svg")
for lo, hi in [(.1, .2), (.2, .4), (.4, 1.0)]:
    s = (cen >= lo) & (cen <= hi); print(f"{lo}-{hi} Hz R 平均 {np.exp(np.log(R[s]).mean()):.2f}, 範囲 {R[s].min():.2f}-{R[s].max():.2f}")
print("R<1 の割合(0.1-1 Hz): %.0f%%" % (100 * (R[cen >= .1] < 1).mean()))
# 参考: 以前の「有意」の再確認(帯域0.2-0.4 Hz, 5対5並べ替え, ドリフト除去あり/なし)
import itertools
HL = [(n, "dots_head_locked") for n in ("002", "003", "006", "007", "010")]; WL = [(n, "dots_world_locked") for n in ("001", "004", "005", "008", "009")]
def brms(x, drift):
    x = x - x.mean()
    if drift: x = x - sosfiltfilt(SOS, x)
    else: t = np.arange(len(x)) / FS; x = x - np.polyval(np.polyfit(t, x, 1), t)
    w = np.hanning(len(x)); ff = np.fft.rfftfreq(len(x), 1 / FS); a = np.abs(np.fft.rfft(x * w)) * 2 / w.sum(); m = (ff >= .2) & (ff < .4)
    return np.log(np.sqrt(np.mean(a[m] ** 2)))
for drift in (False, True):
    h = np.array([brms(C.load("kishi", n, k), drift) for n, k in HL]); w = np.array([brms(C.load("kishi", n, k), drift) for n, k in WL]); v = np.r_[w, h]; obs = abs(w.mean() - h.mean()); c = tot = 0
    for idx in itertools.combinations(range(10), 5):
        msk = np.zeros(10, bool); msk[list(idx)] = True; c += abs(v[msk].mean() - v[~msk].mean()) >= obs - 1e-12; tot += 1
    print("帯域0.2-0.4 Hz 比 %.2f, 両側並べ替え p=%.3f (%s)" % (np.exp(w.mean() - h.mean()), c / tot, "ドリフト除去" if drift else "直線トレンド除去のみ"))
