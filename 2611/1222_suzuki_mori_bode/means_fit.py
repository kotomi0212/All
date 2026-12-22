"""周期平均(各周波数1点=5点/人)にモデルを当てはめ直す。
平均: ゲイン=算術平均, 位相=円平均, コヒーレンス=算術平均。重みは fit_models.py と同じ式(平均コヒーレンスから)。
n = 2×5 = 10 と少ないので、AIC・AICc(小標本補正)・BICを出す。  AICc = AIC + 2k(k+1)/(n-k-1)
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fit_models as fm
import nodelay_fit
from nodelay_fit import frf_r2

data = pd.concat([pd.read_csv(HERE / "frf_1cycle_8trials.csv", encoding="utf-8-sig"),
                  pd.read_csv(HERE / "frf_1cycle_8trials_otsubo_seguchi.csv", encoding="utf-8-sig")])
means = (data.assign(c=np.exp(1j * np.radians(data.phase_deg))).groupby(["subject", "frequency_hz"])
         .agg(gain_ms=("gain_ms", "mean"), c=("c", "mean"), coherence=("coherence", "mean")).reset_index())
means["phase_deg"] = np.degrees(np.angle(means.c)); means = means.drop(columns="c")
means.round(4).to_csv(HERE / "frf_means.csv", index=False, encoding="utf-8-sig")

rows = []
for subject in ["suzuki_ta", "mori", "otsubo", "seguchi"]:
    d = means[means.subject == subject]
    for name in fm.MODELS:
        r = fm.fit(d, name); n, k = r["n"], r["k"]
        rows.append(dict(subject=subject, model=name, delay=r["delay"], k=k, n=n, chi2=r["chi2"], AIC=r["AIC"],
                         AICc=r["AIC"] + 2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else np.nan, BIC=r["BIC"],
                         R2_frf=frf_r2(d, r["fn"], r["x"], r["delay"]), **r["params"]))
t = pd.DataFrame(rows)
for c in ("AIC", "AICc", "BIC"):
    t["d" + c] = t[c] - t.groupby("subject")[c].transform("min")
t.round(3).to_csv(HERE / "means_fit_all.csv", index=False, encoding="utf-8-sig")
order = list(fm.MODELS); cols = ["suzuki_ta", "mori", "otsubo", "seguchi"]
for c in ("dAIC", "dAICc", "dBIC"):
    print(c); print(t.pivot(index="model", columns="subject", values=c).reindex(order)[cols].round(1).to_string())
print("chi2 / R2_frf (D2)"); print(t[t.model.str.startswith("D2")][["subject", "chi2", "R2_frf", "K", "fn", "zeta", "Tz"]].round(3).to_string(index=False))
print(t.pivot(index="model", columns="subject", values="R2_frf").reindex(order)[cols].round(2).to_string())
