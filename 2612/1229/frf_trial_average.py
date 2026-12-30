"""試行平均してからFRF推定。被験者×周波数ごとに5試行の入力(視覚速度)・出力(推定COM)を刺激開始でそろえて平均し、
周期別H1(第1〜15周期)・安定性(ゲイン±20%/位相±15°で末尾3周期以上)・全区間FRFを出す。
試行を復元抽出(5試行から5試行)して平均→FRFを繰り返し、95%区間で個人差を判定。"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frf_lib as Q
import frf_lib as Q
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
RATE = 100; CYCLES = 15; NB = 5000
rng = np.random.default_rng(0)

def waveforms(folder, f0):
    meta = json.loads(next(folder.glob("*metadata.json")).read_text(encoding="utf-8-sig"))
    if meta["termination"] != "complete": return None
    ct, com, el, vel, *_ = Q.read_signals(folder, meta)
    t = np.arange(int(CYCLES / f0 * RATE)) / RATE
    return np.interp(t, el, vel, left=0), np.interp(t, ct, com)

def cycle_coef(u, y, f0):
    P = int(round(RATE / f0)); out = []
    for k in range(CYCLES):
        s = slice(k * P, (k + 1) * P); tt = np.arange(P) / RATE
        X = np.c_[np.ones(P), tt - tt.mean(), np.sin(2*np.pi*f0*tt), np.cos(2*np.pi*f0*tt)]
        cu = np.linalg.lstsq(X, u[s], rcond=None)[0]; cy = np.linalg.lstsq(X, y[s], rcond=None)[0]
        out.append((cu[2] + 1j*cu[3], cy[2] + 1j*cy[3]))
    return np.array(out)   # (cycle, [U, Y])

def frf_from(U, Y, first):  # H1 over cycles first..end
    return np.sum(Y[first-1:] * U[first-1:].conj()) / np.sum(abs(U[first-1:]) ** 2)

res = []; fig, ax = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
for fi, f0 in enumerate((0.2, 0.4)):
    for si, s in enumerate(Q.SUBJ):
        W = [w for fo in sorted(Q.SAVED.glob(f"20261220_{s}_pilot_ap_single_sine_20cm_s_{f0}hz_15cycles_*")) if (w := waveforms(fo, f0))]
        U = np.array([cycle_coef(u, y, f0)[:, 0] for u, y in W]); Y = np.array([cycle_coef(u, y, f0)[:, 1] for u, y in W])
        Um, Ym = U.mean(0), Y.mean(0)           # 試行平均(複素係数の平均 = 波形平均と等価: 回帰は線形)
        H = Ym / Um; ref = frf_from(Um, Ym, 4)
        # 安定性: 開始周期ごとに末尾(最低3周期)の各周期が参照±20%/±15°か
        stable = None
        for first in range(1, CYCLES - 2):
            r = frf_from(Um, Ym, first); ok = all(abs(abs(H[k] / r) - 1) <= .2 and abs(np.degrees(np.angle(H[k] / r))) <= 15 for k in range(first - 1, CYCLES))
            if ok: stable = first; break
        # 試行ブートストラップ(第4周期以降)
        bs = []
        for _ in range(NB):
            idx = rng.integers(0, len(W), len(W)); bs.append(frf_from(Um * 0 + U[idx].mean(0), Y[idx].mean(0), 4))
        bs = np.array(bs); g = 1000 * abs(bs); p = np.degrees(np.angle(bs / ref)) + np.degrees(np.angle(ref))
        res.append(dict(f0=f0, subj=s, n=len(W), gain_ms=1000*abs(ref), phase_deg=np.degrees(np.angle(ref)), gain_lo=np.percentile(g, 2.5), gain_hi=np.percentile(g, 97.5),
                        phase_lo=np.percentile(p, 2.5), phase_hi=np.percentile(p, 97.5), stable_from_cycle=stable))
        if f0 == 0.2:
            ax[0, si].plot(np.arange(1, CYCLES+1), 1000*abs(H), "o-"); ax[0, si].axhline(1000*abs(ref), ls="--", c="gray")
            ax[1, si].plot(np.arange(1, CYCLES+1), np.degrees(np.angle(H / ref)) + np.degrees(np.angle(ref)), "o-"); ax[1, si].axhline(np.degrees(np.angle(ref)), ls="--", c="gray")
            ax[0, si].set_title(f"{s} 0.2 Hz 5試行平均"); ax[1, si].set_xlabel("周期")
R = pd.DataFrame(res); R.round(1).to_csv(HERE / "frf_trial_average.csv", index=False, encoding="utf-8-sig")
print(R.round(1).to_string(index=False))
ax[0, 0].set_ylabel("ゲイン [ms]"); ax[1, 0].set_ylabel("位相 [deg]")
fig.tight_layout(); fig.savefig(HERE / "frf_trial_average_cycles.png", dpi=120)
# 個人差: 95%区間が重ならない組
for f0, g in R.groupby("f0"):
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        x, y = g.iloc[a], g.iloc[b]
        print(f"{f0}Hz {x.subj} vs {y.subj}: ゲイン区間 {'重ならない' if x.gain_hi < y.gain_lo or y.gain_hi < x.gain_lo else '重なる'} / 位相区間 {'重ならない' if x.phase_hi < y.phase_lo or y.phase_hi < x.phase_lo else '重なる'}")
