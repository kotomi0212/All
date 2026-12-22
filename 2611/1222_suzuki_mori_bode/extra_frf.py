"""12/22 の otsubo(試行11〜18)・seguchi(試行101〜108)の0.1->0.5 Hz上昇スイープ8試行から、bode_1cycle.py と同じ手順で周期別FRFを求める。"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import bode_1cycle as b
from bode_1cycle import RATE, SOURCE, CONDITION, load_trial, source_file, cycle_coefficients

TRIALS = {"otsubo": range(11, 19), "seguchi": range(101, 109)}
rows = []
for subject, trials in TRIALS.items():
    date = "20261222"
    folder = SOURCE / f"{date}_{subject}_{CONDITION.removeprefix('study_')}_{trials[0]:03}"
    stimulus = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]
    time = np.arange(round(stimulus["duration_s"] * RATE) + 1) / RATE
    loaded = [load_trial(SOURCE, t, time, subject, date, CONDITION) for t in trials]
    velocity = np.array([v for v, *_ in loaded]); target = np.array([t for _, t, *_ in loaded])
    assert np.isfinite(velocity).all() and np.isfinite(target).all()
    for block in stimulus["frequency_blocks"]:
        coeff = np.array([cycle_coefficients(time, v, t, block) for v, t in zip(velocity, target)])
        u, y = coeff[..., 0], coeff[..., 1]
        for c in range(u.shape[1]):
            yu = (y[:, c] * u[:, c].conj()).sum(); uu = (abs(u[:, c]) ** 2).sum(); yy = (abs(y[:, c]) ** 2).sum(); h = yu / uu
            rows.append(dict(subject=subject, frequency_hz=block["frequency_hz"], cycle=c + 1, gain_ms=1000 * abs(h),
                             phase_deg=np.degrees(np.angle(h)), coherence=abs(yu) ** 2 / (uu * yy)))
d = pd.DataFrame(rows)
d.to_csv(Path(__file__).resolve().parent / "frf_1cycle_8trials_otsubo_seguchi.csv", index=False, float_format="%.9g", encoding="utf-8-sig")
print(d.groupby(["subject", "frequency_hz"])[["gain_ms", "phase_deg", "coherence"]].mean().round(2).to_string())
