"""平均片振幅の収束試行数: |平均(n)-平均(n+1)|/平均(n+1) <= 5% が、そのn以降すべてのnで成り立つ最小のn。"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCES = {"suzuki_ta": HERE.parent / "1221_suzuki_sweep/bootstrap_amplitude.csv",
           "mori": HERE / "bootstrap_amplitude_mori.csv"}
THRESHOLD = 5.0


def main():
    rows = []
    for subject, path in SOURCES.items():
        for f, g in pd.read_csv(path).groupby("Hz"):
            mean = g.sort_values("n").mean_mm.to_numpy()
            change = 100 * abs(mean[:-1] - mean[1:]) / mean[1:]  # n -> n+1 (n = 1..9)
            ok = change <= THRESHOLD
            n = next(i + 1 for i in range(len(ok)) if ok[i:].all()) if ok[-1] else np.nan
            rows.append(dict(subject=subject, Hz=f, converged_n=n, mean_at_10_mm=mean[-1],
                             max_change_after_pct=change[int(n) - 1:].max() if n == n else np.nan,
                             **{f"chg_{i + 1}to{i + 2}_pct": c for i, c in enumerate(change)}))
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "convergence_table.csv", index=False, float_format="%.4g", encoding="utf-8-sig")
    print(table.iloc[:, :5].round(3).to_string(index=False))
    print(table.round(1).iloc[:, [0, 1] + list(range(5, 14))].to_string(index=False))


if __name__ == "__main__":
    main()
