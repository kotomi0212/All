import matplotlib; matplotlib.rcParams["svg.fonttype"] = "none"
"""実験1(kishi 12/30 点群壁): 映像固定(head_locked)・空間固定(world_locked)の代表1試行ずつの前後COP生波形(オフセット除去のみ)。
代表の選び方: 各条件5試行のうち、0.05-1.0 Hz 帯域RMSが条件内の中央値の試行(=中央値に最も近い試行)。"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; ALL = HERE.parents[1]
sys.path.insert(0, str(ALL / "2612/1228"))
import plot_ito_mura_cop_overlay as C
C.DATE["kishi"] = "20261230"
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
FS = 100.0
HL = [(n, "dots_head_locked") for n in ("002", "003", "006", "007", "010")]
WL = [(n, "dots_world_locked") for n in ("001", "004", "005", "008", "009")]
def brms(x):
    t = np.arange(len(x)) / FS; x = x - np.polyval(np.polyfit(t, x, 1), t); w = np.hanning(len(x))
    f = np.fft.rfftfreq(len(x), 1 / FS); a = np.abs(np.fft.rfft(x * w)) * 2 / w.sum(); m = (f >= .05) & (f <= 1.0)
    return np.sqrt(np.sum(a[m] ** 2) / 2)
def pick(L):
    xs = {n: C.load("kishi", n, k) for n, k in L}; r = {n: brms(x) for n, x in xs.items()}
    med = np.median(list(r.values())); n = min(r, key=lambda k: abs(r[k] - med)); return n, xs[n], r
sel = {}
fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True, sharey=True)
for a, (lab, L, c) in zip(ax, (("映像固定(頭部固定)", HL, "tab:blue"), ("空間固定", WL, "tab:green"))):
    n, x, r = pick(L); x = x - x.mean(); t = np.arange(len(x)) / FS; sel[lab] = n
    a.plot(t, x, c=c, lw=.9); a.set_ylabel("COP前後 [mm]"); a.grid(alpha=.3)
    a.set_title(f"{lab}: 試行{n}(帯域RMS {r[n]:.2f} mm, 条件内の中央値; 5試行 {min(r.values()):.2f}-{max(r.values()):.2f} mm)", fontsize=10)
    print(lab, "代表", n, {k: round(v, 2) for k, v in r.items()}, "p-p %.1f mm, SD %.2f mm" % (np.ptp(x), x.std()))
ax[-1].set_xlabel("時間 [s]"); fig.suptitle("実験1 kishi 12/30 点群壁: 代表試行のCOP前後方向 生波形(オフセット除去のみ)", fontsize=11)
plt.tight_layout(); plt.savefig(HERE / "exp1_representative_cop.png", dpi=140); plt.savefig(HERE / "exp1_representative_cop.svg", format="svg")
