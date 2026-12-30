"""静止立位COP前後PSDの低周波帯(0.05-0.5 Hz)で、1/fトレンドを除いた残差(=ピーク構造)が
同一人物の試行間で再現するかを、個人内 vs 個人間の相関で評価する。被験者1は12/28と12/29をまたぐ。"""
import sys
from pathlib import Path
import itertools, numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "1228"))
import plot_ito_mura_cop_overlay as C
from plot_quiet_psd_low_band import SUBJ, psd

P = {}
for label, key, trials in SUBJ:
    who = {"mura29": "被験者1", "mura": "被験者1"}.get(key, key)
    for num, cond in trials:
        f, p = psd(C.load(key, num, "force_only"))
        s = (f >= 0.05) & (f <= 0.5)
        lf, lp = np.log10(f[s]), np.log10(p[s])
        res = lp - np.polyval(np.polyfit(lf, lp, 1), lf)       # 両対数の直線トレンドを除去
        P[(who, label, num, cond)] = (res, np.polyfit(lf, lp, 1)[0])
for k, (_, sl) in P.items(): print(f"{k[0]} {k[1]} {k[2]} {k[3]}: 両対数傾き {sl:.2f}")
within, between = [], []
for (a, ra), (b, rb) in itertools.combinations(P.items(), 2):
    r = np.corrcoef(ra[0], rb[0])[0, 1]
    (within if a[0] == b[0] else between).append(r)
print(f"\n残差スペクトルの相関 個人内 n={len(within)} 平均 {np.mean(within):+.2f} (SD {np.std(within):.2f}) / 個人間 n={len(between)} 平均 {np.mean(between):+.2f} (SD {np.std(between):.2f})")
