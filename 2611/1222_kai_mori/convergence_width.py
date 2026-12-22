"""90%区間幅による収束試行数(2定義)。いずれも「そのn以降すべてで成立する最小のn」。

A: 幅の減少率 (w(n)-w(n+1))/w(n) <= 5%   (n=1..9、n+1=10まで)
B: 幅の最終値比 w(n)/w(10) <= 1.2
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCES = {"suzuki_ta": HERE.parent / "1221_suzuki_sweep/bootstrap_amplitude.csv",
           "mori": HERE / "bootstrap_amplitude_mori.csv"}


def first_sustained(ok):
    return next((i + 1 for i in range(len(ok)) if ok[i:].all()), np.nan)


rows = []
for subject, path in SOURCES.items():
    for f, g in pd.read_csv(path).groupby("Hz"):
        g = g.sort_values("n")
        w = (g.hi90_mm - g.lo90_mm).to_numpy()
        decrease = 100 * (w[:-1] - w[1:]) / w[:-1]
        rows.append(dict(subject=subject, Hz=f, A_decrease_le_5pct=first_sustained(decrease <= 5),
                         B_ratio_le_1p2=first_sustained(w / w[-1] <= 1.2), width90_n10_mm=w[-1],
                         width_over_mean_n10_pct=100 * w[-1] / g.mean_mm.iloc[-1]))
table = pd.DataFrame(rows)
table.to_csv(HERE / "convergence_width.csv", index=False, float_format="%.4g", encoding="utf-8-sig")
print(table.round(2).to_string(index=False))
