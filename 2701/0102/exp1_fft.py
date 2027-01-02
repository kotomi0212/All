import matplotlib; matplotlib.rcParams["svg.fonttype"] = "none"
"""実験1(kishi 12/30 点群壁): COP前後のFFT振幅スペクトル。映像固定(頭部固定) vs 空間固定。
処理: 100 s, 直線トレンド除去+ハン窓, 振幅は窓和で補正(片側 2|X|/ΣW)。上段=代表試行(006, 004), 下段=各5試行(薄線)と5試行平均(太線)。"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; ALL = HERE.parents[1]
sys.path.insert(0, str(ALL / "2612/1228"))
import plot_ito_mura_cop_overlay as C
C.DATE["kishi"] = "20261230"
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
FS = 100.0
HL = [(n, "dots_head_locked") for n in ("002", "003", "006", "007", "010")]
WL = [(n, "dots_world_locked") for n in ("001", "004", "005", "008", "009")]
REP = {"head": "006", "world": "004"}
def amp(x):
    t = np.arange(len(x)) / FS; x = x - np.polyval(np.polyfit(t, x, 1), t); w = np.hanning(len(x))
    return np.fft.rfftfreq(len(x), 1 / FS), np.abs(np.fft.rfft(x * w)) * 2 / w.sum()
S = {}
for key, L in (("head", HL), ("world", WL)):
    for n, k in L:
        f, a = amp(C.load("kishi", n, k)); S[(key, n)] = a
m = (f > 0) & (f <= 1.0); F = f[m]
mean = {k: np.mean([S[(k, n)] for n in (HL if k == "head" else WL) and [x for x, _ in (HL if k == "head" else WL)]], axis=0)[m] for k in ("head", "world")}
pd.DataFrame(dict(freq_hz=F, **{f"{k}_{n}_mm": S[(k, n)][m] for (k, n) in S}, head_mean_mm=mean["head"], world_mean_mm=mean["world"])).to_csv(HERE / "exp1_fft.csv", index=False)
COL = {"head": "tab:blue", "world": "tab:green"}; LAB = {"head": "映像固定", "world": "空間固定"}
fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True, sharey=True)
for k in COL: ax[0].plot(F, S[(k, REP[k])][m], c=COL[k], lw=1.5, label=f"{LAB[k]}(試行{REP[k]})")
for k in COL:
    for n in [x for x, _ in (HL if k == "head" else WL)]: ax[1].plot(F, S[(k, n)][m], c=COL[k], lw=.6, alpha=.3)
    ax[1].plot(F, mean[k], c=COL[k], lw=2, label=f"{LAB[k]} 5試行平均")
ax[0].set_title("代表試行"); ax[1].set_title("5試行(薄線=各試行, 太線=平均)")
for a in ax: a.set_ylabel("COP前後 振幅 [mm]"); a.grid(alpha=.3); a.legend(fontsize=9)
ax[1].set_xlabel("周波数 [Hz]"); ax[0].set_xlim(0, 1)
fig.suptitle("実験1 kishi 12/30 点群壁: COP前後方向のFFT振幅スペクトル(100 s, トレンド除去+ハン窓)", fontsize=11)
plt.tight_layout(); plt.savefig(HERE / "exp1_fft.png", dpi=140); plt.savefig(HERE / "exp1_fft.svg", format="svg")
