"""全9モデル x 4人: k, chi2, AIC, BIC(25点・コヒーレンス重み), FRFのR^2, 波形VAF(全体, 0.2-0.4 Hz)。d2_fit_all.py と同じ手順。"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1220_otsubo_sweep")); sys.path.insert(0, str(HERE.parent / "261130")); sys.path.insert(0, str(HERE))
import fit_models as fm
from nodelay_fit import frf_r2
from waveform_fit import CONDITION, SOURCE, RATE, load_trial, predict, vaf, source_file
SUBJ = {"suzuki_ta": ("20261221", range(1, 9)), "mori": ("20261222", range(1, 9)), "otsubo": ("20261222", range(11, 19)), "seguchi": ("20261222", range(101, 109))}
data = pd.concat([pd.read_csv(HERE/"frf_1cycle_8trials.csv", encoding="utf-8-sig"), pd.read_csv(HERE/"frf_1cycle_8trials_otsubo_seguchi.csv", encoding="utf-8-sig")])
rows = []
for subject, (date, trials) in SUBJ.items():
    d = data[data.subject == subject]
    folder = SOURCE / f"{date}_{subject}_{CONDITION.removeprefix('study_')}_{trials[0]:03}"
    stim = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]
    time = np.arange(round(stim["duration_s"]*RATE)+1)/RATE
    loaded = [load_trial(SOURCE, t, time, subject, date, CONDITION) for t in trials]
    U = np.array([v for v, *_ in loaded]); Y = np.array([t for _, t, *_ in loaded])
    for name in fm.MODELS:
        r = fm.fit(d, name); fn, delay = r["fn"], r["delay"]
        P = np.array([predict(time, u, lambda p, f, _d: fn(p, f, delay), r["x"]) for u in U]); vafs = {}
        for b in stim["frequency_blocks"]:
            s, e = b["analysis_interval_s"]; m = (time >= s) & (time <= e)
            vafs[b["frequency_hz"]] = np.mean([vaf(Y[k][m], P[k][m], time[m]) for k in range(len(U))])
        rows.append(dict(subject=subject, model=name, k=r["k"], chi2=r["chi2"], AIC=r["AIC"], BIC=r["BIC"], R2_frf=frf_r2(d, fn, r["x"], delay),
                         VAF_all=np.mean(list(vafs.values())), VAF_02_04=np.mean([vafs[x] for x in (0.2, 0.3, 0.4)])))
t = pd.DataFrame(rows); t["dAIC"] = t.AIC-t.groupby("subject").AIC.transform("min"); t["dBIC"] = t.BIC-t.groupby("subject").BIC.transform("min")
t.round(3).to_csv(HERE/"all_models_table.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220)
for s in SUBJ: print(s); print(t[t.subject == s].drop(columns="subject").round(2).to_string(index=False))
