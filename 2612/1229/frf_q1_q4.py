"""Q1-Q4: 12/20の単一正弦(0.2, 0.4 Hz, 15周期, 各5試行)を3名(kai, mura, otsubo)で。
入力=Quest視覚速度, 出力=床反力推定COM(園部・井上式, 既存read_signals)。seguchi本人は対象外。"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
ALL = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ALL / "2611/261130")); sys.path.insert(0, str(ALL / "2611/1211_seguchi_repeats"))
from plot_grid_ap_com import read_signals
SAVED = ALL / "research_sync/recordings/saved"; RATE = 100
SUBJ = ["kai", "mura", "otsubo"]

def h1(u, y):
    return np.sum(y * u.conj()) / np.sum(abs(u) ** 2)

def trial(folder, f0, cycles=15):
    meta = json.loads(next(folder.glob("*metadata.json")).read_text(encoding="utf-8-sig"))
    if meta["termination"] != "complete": return None
    ct, com, el, vel, *_ = read_signals(folder, meta)
    T = cycles / f0; t = np.arange(int(T * RATE)) / RATE
    u = np.interp(t, el, vel, left=0); y = np.interp(t, ct, com)
    P = int(round(RATE / f0)); n = (len(t) // P)
    # 各周期: 定数+直線+sin+cos回帰
    H = []
    for k in range(n):
        s = slice(k * P, (k + 1) * P); tt = t[s]
        X = np.c_[np.ones(P), tt - tt.mean(), np.sin(2*np.pi*f0*tt), np.cos(2*np.pi*f0*tt)]
        cu = np.linalg.lstsq(X, u[s], rcond=None)[0]; cy = np.linalg.lstsq(X, y[s], rcond=None)[0]
        H.append((cy[2] + 1j*cy[3]) / (cu[2] + 1j*cu[3]) if False else (cy[3]*1j + cy[2]) / (cu[3]*1j + cu[2]))
    H = np.array(H)
    # 全区間(第4周期以降)のH1 と SNR(f0ビンのCOM振幅 / 近傍±6ビン中央値)
    yd = y - np.polyval(np.polyfit(t, y, 1), t); Y = np.fft.rfft(yd); fr = np.fft.rfftfreq(len(yd), 1/RATE)
    i0 = np.argmin(abs(fr - f0)); nb = np.r_[i0-6:i0-1, i0+2:i0+7]
    snr = abs(Y[i0]) / np.median(abs(Y[nb]))
    ud = u - np.polyval(np.polyfit(t, u, 1), t); U = np.fft.rfft(ud)
    Hall = Y[i0] / U[i0]
    return dict(H=Hall, cyc=H, snr=snr)

def gp(h): return 1000 * abs(h), np.degrees(np.angle(h))
rows, cyc = [], []
for f0 in (0.2, 0.4):
    for s in SUBJ:
        for folder in sorted(SAVED.glob(f"20261220_{s}_pilot_ap_single_sine_20cm_s_{f0}hz_15cycles_*")):
            r = trial(folder, f0)
            if r is None: print("skip", folder.name); continue
            g, p = gp(r["H"]); rows.append(dict(f0=f0, subj=s, trial=folder.name[-3:], gain_ms=g, phase_deg=p, snr=r["snr"], H=r["H"]))
            for k, h in enumerate(r["cyc"]): cyc.append(dict(f0=f0, subj=s, trial=folder.name[-3:], cycle=k+1, H=h))
D = pd.DataFrame(rows); C = pd.DataFrame(cyc)
D.drop(columns="H").to_csv("frf_trials.csv", index=False, encoding="utf-8-sig")
print("=== Q1 刺激周波数でのSNR(f0ビン/近傍中央値) ===")
print(D.groupby(["f0", "subj"]).snr.agg(["min", "median", "max"]).round(1).to_string())
print("SNR>3の試行割合:", (D.snr > 3).mean().round(2), " SNR>5:", (D.snr > 5).mean().round(2))
print("\n=== Q2 周期ごとのFRFの安定性(第6〜15周期の周期間ばらつき, 試行内) ===")
for (f0, s, t), g in C.groupby(["f0", "subj", "trial"]):
    pass
late = C[C.cycle >= 6].copy()
def cv(g):
    ref = g.H.mean(); gain = abs(g.H) / abs(ref); ph = np.degrees(np.angle(g.H / ref))
    return pd.Series(dict(gain_cv_pct=100 * np.std(gain), phase_sd_deg=np.std(ph)))
q2 = late.groupby(["f0", "subj", "trial"]).apply(cv, include_groups=False)
print(q2.groupby(["f0", "subj"]).median().round(1).to_string())
print("全試行中央値: ゲインCV %.0f%%, 位相SD %.0f°" % (q2.gain_cv_pct.median(), q2.phase_sd_deg.median()))
print("\n=== Q3 同一人物の試行間(5試行) ===")
def spread(g):
    ref = g.H.mean(); return pd.Series(dict(gain_cv_pct=100 * np.std(abs(g.H)) / np.mean(abs(g.H)), phase_sd_deg=np.degrees(np.sqrt(-2*np.log(abs(np.mean(g.H/abs(g.H))))))))
Dh = D.copy(); q3 = Dh.groupby(["f0", "subj"]).apply(spread, include_groups=False); print(q3.round(1).to_string())
print("\n=== Q4 個人間差(一元配置, 試行をlog gain / 位相で) ===")
for f0, g in D.groupby("f0"):
    for name, val in (("log10 gain", np.log10(g.gain_ms)), ("位相[deg]", None)):
        if val is None:
            ref = np.angle(g.H.mean()); val = pd.Series(np.degrees(np.angle(g.H / np.exp(1j*ref))), index=g.index)
        groups = [val[g.subj == s].to_numpy() for s in SUBJ]
        F, p = stats.f_oneway(*groups); k = len(groups); n = np.mean([len(x) for x in groups])
        msb = sum(len(x) * (x.mean() - val.mean()) ** 2 for x in groups) / (k - 1); msw = sum(((x - x.mean()) ** 2).sum() for x in groups) / (len(val) - k)
        icc = (msb - msw) / (msb + (n - 1) * msw)
        print(f"{f0} Hz {name}: F={F:.1f}, p={p:.3g}, ICC(1,1)={icc:.2f}  人ごとの平均: " + ", ".join(f"{s}={np.mean(x):.2f}" for s, x in zip(SUBJ, groups)))
print("\n人ごとの平均ゲイン[ms]/位相[deg]:")
print(D.groupby(["f0", "subj"]).agg(gain=("gain_ms", "mean"), phase=("phase_deg", "mean")).round(1).to_string())
