import matplotlib; matplotlib.rcParams["svg.fonttype"] = "none"
"""実験2(kishi 12/30, 46周波数刺激): 周波数応答 H_vis(f) = COP前後[mm] / 刺激速度[m/s]。5試行(011,012,113,114,115; 013は途中終了で除外)。
100 s窓FFT(0.01 Hz刻み, 各ビン=刺激成分, 窓なし・COPは直線トレンド除去)。H と コヒーレンスは 試行をまたいだクロス/パワースペクトルを±3ビン(±0.03 Hz)平滑化して算出。
コヒーレンスの有意水準(95%) = 1 - 0.05^(1/(L-1)), L = 試行数×(2M+1) = 35。ゲインの帯=試行のブートストラップ(5試行を復元抽出, 2000回)の95%区間。
Ω2 = コヒーレンスが有意水準を超える連続帯域(応答が有意に検出できる帯域)。"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; ALL = HERE.parents[1]
sys.path.insert(0, str(ALL / "2611/261130")); sys.path.insert(0, str(ALL / "2611/1211_seguchi_repeats"))
from plot_grid_ap_com import read_signals, source_file
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
FS = 100; N = 100 * FS; t = np.arange(N) / FS; fr = np.fft.rfftfreq(N, 1 / FS); K = np.arange(5, 51); f = fr[K]; M = 3
U, Y, names = [], [], []
for d in sorted((ALL / "research_sync/recordings/saved").glob("20261230_kishi_100s_bandlimited_005_05hz_equal_velocity_30cm_*")):
    meta = json.loads(next(d.glob("*metadata.json")).read_text(encoding="utf-8-sig"))
    if meta["termination"] != "complete": continue
    ct, _, el, vel, *_ = read_signals(d, meta); b = pd.read_csv(source_file(d, "combalance.csv")); cop = (b.sensor_Mx_Nm / b.sensor_Fz_N).to_numpy() * 1000
    u = np.interp(t, el, vel, left=0, right=0); y = np.interp(t, ct, cop); y = y - np.polyval(np.polyfit(t, y, 1), t)
    U.append(np.fft.rfft(u)); Y.append(np.fft.rfft(y)); names.append(d.name[-3:])
U, Y = np.array(U), np.array(Y); n = len(U); kk = np.arange(5 - M, 50 + M + 1)
def sm(x): return np.convolve(x, np.ones(2 * M + 1), "valid")
def est(idx):
    u, y = U[idx][:, kk], Y[idx][:, kk]; Sxy = sm((y * u.conj()).sum(0)); Sxx = sm((abs(u) ** 2).sum(0)); Syy = sm((abs(y) ** 2).sum(0))
    return Sxy / Sxx, abs(Sxy) ** 2 / (Sxx * Syy)
H, coh = est(np.arange(n)); L = n * (2 * M + 1); thr = 1 - .05 ** (1 / (L - 1))
rng = np.random.default_rng(0); G = np.array([abs(est(rng.integers(0, n, n))[0]) for _ in range(2000)]); glo, ghi = np.percentile(G, [2.5, 97.5], axis=0)
sig = coh > thr
runs = []; i = 0
while i < len(f):
    if sig[i]:
        j = i
        while j + 1 < len(f) and sig[j + 1]: j += 1
        runs.append((i, j)); i = j + 1
    else: i += 1
om = max(runs, key=lambda r: coh[r[0]:r[1] + 1].sum()) if runs else None
pd.DataFrame(dict(freq_hz=f, gain_mm_per_mps=abs(H), gain_lo95=glo, gain_hi95=ghi, phase_deg=np.degrees(np.angle(H)), coherence=coh, coh_threshold=thr)).to_csv(HERE / "exp2_frf.csv", index=False)
print("試行", names, f"有意水準(95%) {thr:.3f} (L={L})")
print("コヒーレンス有意な帯域:", [(round(f[a], 2), round(f[b], 2)) for a, b in runs]); print("Ω2(主な帯域):", (round(f[om[0]], 2), round(f[om[1]], 2)) if om else None)
k = abs(H).argmax(); print("ゲイン最大 %.0f mm/(m/s) @ %.2f Hz (95%%区間 %.0f-%.0f)" % (abs(H)[k], f[k], glo[k], ghi[k]))
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.fill_between(f, glo, ghi, color="k", alpha=.15, label="95%区間(試行ブートストラップ, 5試行を復元抽出×2000回)"); ax.plot(f, abs(H), "k", lw=2, label="ゲイン |H_vis|")
ax.set_ylabel("ゲイン |H_vis| [mm/(m/s)]"); ax.set_xlabel("周波数 [Hz]"); ax.set_ylim(bottom=0); ax.grid(alpha=.3); ax.legend(fontsize=8)
ax.set_title("実験2 kishi 12/30 ゲイン線図(5試行, 100 s窓・±0.03 Hz平滑化)", fontsize=10)
plt.tight_layout(); plt.savefig(HERE / "exp2_frf.png", dpi=140); plt.savefig(HERE / "exp2_frf.svg", format="svg")
