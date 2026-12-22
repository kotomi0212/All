"""必要試行数の見積もり: 90%区間の幅 w(n) を w = c / n^b で当てはめ、半幅/平均(相対精度)が目標以下になる試行数を求める。

平均はn=10の値で固定。実測(n<=10)で達するならその値、達しなければ当てはめ曲線で外挿(試行数が増えても平均・ばらつきが変わらない仮定)。
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCES = {"suzuki_ta": HERE.parent / "1221_suzuki_sweep/bootstrap_amplitude.csv",
           "mori": HERE / "bootstrap_amplitude_mori.csv"}
TARGETS = (50, 30, 20)  # 半幅/平均 [%]

rows = []
for subject, path in SOURCES.items():
    for f, g in pd.read_csv(path).groupby("Hz"):
        g = g.sort_values("n")
        n = g.n.to_numpy(float)
        w = (g.hi90_mm - g.lo90_mm).to_numpy()
        slope, intercept = np.polyfit(np.log(n), np.log(w), 1)
        mean = g.mean_mm.iloc[-1]
        row = dict(subject=subject, Hz=f, mean_mm=mean, exponent=-slope, rel_halfwidth_n10_pct=50 * w[-1] / mean)
        for t in TARGETS:
            need = np.exp((np.log(t / 100 * mean * 2) - intercept) / slope)  # 当てはめ曲線で w = 2*t*mean となるn
            row[f"n_for_{t}pct"] = int(np.ceil(need))
        rows.append(row)
table = pd.DataFrame(rows)
table.to_csv(HERE / "required_trials.csv", index=False, float_format="%.4g", encoding="utf-8-sig")
print(table.round(2).to_string(index=False))
