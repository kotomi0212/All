"""4人(suzuki_ta, mori, otsubo, seguchi)の周期別FRFに全モデルを当てはめ、被験者ごとに最良モデルとの差(ΔAIC, ΔBIC)を出す。"""
import sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fit_models as fm
import nodelay_fit  # D0, D1, D2 を登録
from nodelay_fit import frf_r2

data = pd.concat([pd.read_csv(HERE / "frf_1cycle_8trials.csv", encoding="utf-8-sig"),
                  pd.read_csv(HERE / "frf_1cycle_8trials_otsubo_seguchi.csv", encoding="utf-8-sig")])
rows = []
for subject in ["suzuki_ta", "mori", "otsubo", "seguchi"]:
    d = data[data.subject == subject]
    for name in fm.MODELS:
        r = fm.fit(d, name)
        rows.append(dict(subject=subject, model=name, delay=r["delay"], k=r["k"], chi2=r["chi2"], AIC=r["AIC"], BIC=r["BIC"], R2_frf=frf_r2(d, r["fn"], r["x"], r["delay"])))
t = pd.DataFrame(rows)
t["dAIC"] = t.AIC - t.groupby("subject").AIC.transform("min"); t["dBIC"] = t.BIC - t.groupby("subject").BIC.transform("min")
t.round(3).to_csv(HERE / "model_compare_all.csv", index=False, encoding="utf-8-sig")
order = list(fm.MODELS)
for col in ("dAIC", "dBIC"):
    print(col); print(t.pivot(index="model", columns="subject", values=col).reindex(order)[["suzuki_ta", "mori", "otsubo", "seguchi"]].round(1).to_string())
print(t[t.subject == "mori"][["model", "k"]].set_index("model").T.to_string())
