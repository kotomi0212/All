import matplotlib; matplotlib.rcParams["svg.fonttype"] = "none"
"""実験1 代表試行(映像固定006, 空間固定004): ドリフト(0.05 Hz以下, 4次バターワース零位相)除去後のCOP前後波形のFFT振幅。
処理: 100 s, ハン窓(直線トレンド除去なし), 振幅は窓和で補正(片側 2|X|/ΣW)。薄線=除去前(直線トレンド除去+ハン窓)の参考。"""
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
def amp(x, detrend=False):
    t = np.arange(len(x)) / FS
    x = x - (np.polyval(np.polyfit(t, x, 1), t) if detrend else x.mean()); w = np.hanning(len(x))
    return np.fft.rfftfreq(len(x), 1 / FS), np.abs(np.fft.rfft(x * w)) * 2 / w.sum()
cases = (("映像固定", "006", "dots_head_locked", "tab:blue"), ("空間固定", "004", "dots_world_locked", "tab:green"))
fig, ax = plt.subplots(figsize=(10, 5)); out = {}
for lab, n, k, c in cases:
    x = C.load("kishi", n, k); x = x - x.mean(); y = x - sosfiltfilt(SOS, x)
    f, a0 = amp(x, True); _, a1 = amp(y); m = (f > 0) & (f <= 1.0)
    ax.plot(f[m], a0[m], c=c, lw=.8, alpha=.35); ax.plot(f[m], a1[m], c=c, lw=1.6, label=f"{lab}(試行{n}) ドリフト除去後")
    out[f"{lab}_{n}_before_mm"] = a0[m]; out[f"{lab}_{n}_after_mm"] = a1[m]; F = f[m]
    s = (f >= .05) & (f <= .5); print(lab, n, "0.05-0.5 Hz RMS 除去前 %.2f → 除去後 %.2f mm" % (np.sqrt((a0[s]**2).sum()/2), np.sqrt((a1[s]**2).sum()/2)))
pd.DataFrame(dict(freq_hz=F, **out)).to_csv(HERE / "exp1_fft_detrended.csv", index=False)
ax.axvline(.05, c="gray", ls="--", lw=.8); ax.set_xlim(0, 1); ax.set_ylim(bottom=0); ax.grid(alpha=.3)
ax.set_xlabel("周波数 [Hz]"); ax.set_ylabel("COP前後 振幅 [mm]"); ax.legend(fontsize=9)
ax.set_title("実験1 kishi 12/30 点群壁: ドリフト除去後のCOP前後FFT振幅(太線)と除去前(薄線)  破線=0.05 Hz", fontsize=10)
plt.tight_layout(); plt.savefig(HERE / "exp1_fft_detrended.png", dpi=140); plt.savefig(HERE / "exp1_fft_detrended.svg", format="svg")
