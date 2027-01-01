"""kishi 12/30 点群壁 空間固定(world_locked)5試行: 試行ごとの前後COP FFT振幅(~1 Hz)。
処理は振幅比解析(kishi_ratio_stats.py)と同じ: 直線トレンド除去+ハン窓, 100 s, 振幅は窓和で補正。灰破線=頭部固定5試行の平均スペクトル(参考)。"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1228"))
import plot_ito_mura_cop_overlay as C
C.DATE["kishi"] = "20261230"
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
FS = 100.0
HL = [(n, "dots_head_locked") for n in ("002", "003", "006", "007", "010")]
WL = [(n, "dots_world_locked") for n in ("001", "004", "005", "008", "009")]
def amp(x):
    t = np.arange(len(x)) / FS; x = x - np.polyval(np.polyfit(t, x, 1), t); w = np.hanning(len(x))
    return np.fft.rfftfreq(len(x), 1 / FS), np.abs(np.fft.rfft(x * w)) * 2 / w.sum()
fg = np.arange(.01, 1.0001, .01)
def spec(n, k):
    f, a = amp(C.load("kishi", n, k)); return np.interp(fg, f, a)
W = {n: spec(n, k) for n, k in WL}; Hm = np.mean([spec(n, k) for n, k in HL], axis=0)
pd.DataFrame(dict(freq_hz=fg, **{f"world_{n}_mm": v for n, v in W.items()}, head_mean_mm=Hm)).to_csv(HERE / "kishi_dots_world_cop_fft.csv", index=False)
fig, ax = plt.subplots(5, 1, figsize=(10, 11), sharex=True); top = max(v.max() for v in W.values())
for a, (n, v) in zip(ax, W.items()):
    a.plot(fg, v, color="tab:green", lw=1.5, label=f"空間固定 試行{n}"); a.plot(fg, Hm, color="gray", ls="--", lw=1, label="頭部固定5試行平均(参考)")
    a.set_ylim(0, top * 1.05); a.set_ylabel("COP [mm]"); a.grid(alpha=.3); a.legend(fontsize=8, loc="upper right")
ax[0].set_title("kishi 12/30 点群壁 空間固定5試行: 試行ごとの前後COP FFT振幅"); ax[-1].set_xlabel("周波数 [Hz]")
plt.tight_layout(); plt.savefig(HERE / "kishi_dots_world_cop_fft.png", dpi=130)
for n, v in W.items(): print(n, "最大 %.2f mm @ %.2f Hz; 0.05-0.5Hz RMS %.2f mm" % (v.max(), fg[v.argmax()], np.sqrt((v[(fg >= .05) & (fg <= .5)] ** 2).sum() / 2)))
