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
