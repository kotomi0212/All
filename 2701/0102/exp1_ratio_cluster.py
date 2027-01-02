import matplotlib; matplotlib.rcParams["svg.fonttype"] = "none"
"""実験1 R(f)=空間固定/映像固定 のCOP前後振幅比と、クラスター並べ替え検定(RQ1: R<1 の周波数帯 Ω1)。kishi 12/30 点群壁, 各5試行。
前処理: 0.05 Hz以下のドリフトを除去(4次バターワース零位相) → 100 s, ハン窓FFT振幅。
周波数軸: 中心 0.06-1.00 Hz (0.01 Hz刻み), 各中心で1/3オクターブ幅の帯域RMS(試行ごと)。
統計量: 各周波数で log(帯域RMS) の Welch t (空間固定 - 映像固定)。片側(R<1, t<0)。クラスター形成閾値 t < -t_crit (片側 p<0.05, Welch df)。
クラスター質量 = クラスター内の |t| の和。 帰無分布 = 10試行を5/5に分ける全252通りでの最大クラスター質量。 p = (観測以上の個数)/252 (観測自身を含む)。
図のR(f) = 幾何平均比, 帯=95%区間(log差のWelch t区間)。"""
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.signal import butter, sosfiltfilt
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; ALL = HERE.parents[1]
sys.path.insert(0, str(ALL / "2612/1228"))
import plot_ito_mura_cop_overlay as C
C.DATE["kishi"] = "20261230"
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
FS = 100.0; SOS = butter(4, .05, btype="low", fs=FS, output="sos")
HL = [(n, "dots_head_locked") for n in ("002", "003", "006", "007", "010")]
WL = [(n, "dots_world_locked") for n in ("001", "004", "005", "008", "009")]
def spec(x):
    x = x - x.mean(); y = x - sosfiltfilt(SOS, x); w = np.hanning(len(y))
    return np.fft.rfftfreq(len(y), 1 / FS), np.abs(np.fft.rfft(y * w)) * 2 / w.sum()
cen = np.round(np.arange(.06, 1.0001, .01), 2)
def band(f, a):
    return np.array([np.sqrt(np.mean(a[(f >= c * 2 ** (-1 / 6)) & (f <= c * 2 ** (1 / 6))] ** 2)) for c in cen])
def trials(L):
    out = []
    for n, k in L: f, a = spec(C.load("kishi", n, k)); out.append(band(f, a))
    return np.log(np.array(out))
LH, LW = trials(HL), trials(WL); V = np.vstack([LW, LH]); n1 = 5
def tstat(V, idx):
    a, b = V[idx], V[np.setdiff1d(np.arange(len(V)), idx)]
    se = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b)); return (a.mean(0) - b.mean(0)) / se
def clusters(t, thr):
    m = t < -thr; res = []; i = 0
    while i < len(t):
        if m[i]:
            j = i
            while j + 1 < len(t) and m[j + 1]: j += 1
            res.append((i, j, np.abs(t[i:j + 1]).sum())); i = j + 1
        else: i += 1
    return res
se0 = np.sqrt(LW.var(0, ddof=1) / 5 + LH.var(0, ddof=1) / 5)
dfw = (LW.var(0, ddof=1) / 5 + LH.var(0, ddof=1) / 5) ** 2 / ((LW.var(0, ddof=1) / 5) ** 2 / 4 + (LH.var(0, ddof=1) / 5) ** 2 / 4)
tobs = tstat(V, np.arange(5)); thr = stats.t.ppf(.95, np.median(dfw))
obs = clusters(tobs, thr)
maxnull = []
for idx in itertools.combinations(range(10), 5):
    cl = clusters(tstat(V, np.array(idx)), thr); maxnull.append(max([c[2] for c in cl], default=0))
maxnull = np.array(maxnull)
d = LW.mean(0) - LH.mean(0); R = np.exp(d); tc = stats.t.ppf(.975, dfw)
lo, hi = np.exp(d - tc * se0), np.exp(d + tc * se0)
pd.DataFrame(dict(freq_hz=cen, R=R, R_lo95=lo, R_hi95=hi, t=tobs)).to_csv(HERE / "exp1_ratio_cluster.csv", index=False)
print(f"クラスター形成閾値 t < -{thr:.2f} (片側 p<0.05, df≈{np.median(dfw):.1f}); 並べ替え {len(maxnull)} 通り")
sig = []
for i, j, mass in obs:
    p = (np.sum(maxnull >= mass - 1e-9)) / len(maxnull)
    print(f"  クラスター {cen[i]:.2f}-{cen[j]:.2f} Hz  質量 {mass:.1f}  p={p:.3f}  この帯域の R の範囲 {R[i:j+1].min():.2f}-{R[i:j+1].max():.2f}")
    if p < .05: sig.append((i, j))
print("有意クラスター(Ω1):", [(cen[i], cen[j]) for i, j in sig] or "なし", "  (最大クラスター質量の95%%点 %.1f)" % np.percentile(maxnull, 95))
fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
ax[0].fill_between(cen, lo, hi, color="tab:green", alpha=.2, label="95%区間"); ax[0].plot(cen, R, c="tab:green", lw=2, label="R(f) = 空間固定/映像固定(幾何平均比)")
ax[0].axhline(1, c="gray", lw=.8); ax[0].set_ylabel("R(f)"); ax[0].set_ylim(0, 2.5); ax[0].grid(alpha=.3)
ax[1].plot(cen, tobs, c="k"); ax[1].axhline(-thr, c="r", ls="--", lw=.8, label=f"クラスター形成閾値 t=−{thr:.2f}"); ax[1].axhline(0, c="gray", lw=.5)
for i, j, mass in obs: ax[1].axvspan(cen[i], cen[j], color="orange", alpha=.15)
for i, j in sig:
    for a in ax: a.axvspan(cen[i], cen[j], color="tab:red", alpha=.18)
ax[1].set_ylabel("Welch t (log振幅)"); ax[1].set_xlabel("周波数 [Hz]"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
ttl = "有意クラスター Ω1(赤帯)= " + ", ".join(f"{cen[i]:.2f}–{cen[j]:.2f} Hz" for i, j in sig) if sig else "有意なクラスターなし(p≥0.05)"
ax[0].legend(fontsize=8, loc="upper right"); ax[0].set_title(f"実験1 kishi 12/30 R(f)のクラスター並べ替え検定(片側 R<1, 252通り)  {ttl}\n(橙=閾値を超えたクラスター, 前処理: 0.05 Hz以下ドリフト除去)", fontsize=9)
plt.tight_layout(); plt.savefig(HERE / "exp1_ratio_cluster.png", dpi=140); plt.savefig(HERE / "exp1_ratio_cluster.svg", format="svg")
