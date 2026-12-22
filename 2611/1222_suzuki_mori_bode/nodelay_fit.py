"""無駄時間を入れない2次系モデルの当てはまりを、AIC/BIC・FRFのR^2・波形VAFで比べる。

D0: 2次低域通過      K/(s^2/wn^2+2 z s/wn+1)                 (K,fn,z)      3
D1: 2次帯域通過      Kd s/(s^2/wn^2+2 z s/wn+1)              (Kd,fn,z)     3
D2: 零点付き2次系    K(1+Tz s)/(s^2/wn^2+2 z s/wn+1)         (K,fn,z,Tz)   4
(参考) C: 帯域通過(重根)+無駄時間 Kd s/(1+Ts)^2 e^{-s tau}   joint_fit_c の最良値
FRF R^2 : 重み付き複素R^2 = 1 - sum w|H-Hhat|^2 / sum w|H-Hbar_w|^2, w=1/sd^2(コヒーレンス由来)
波形VAF : waveform_fit.py と同じ(解析区間ごと、平均・直線トレンド除去)。'0.2-0.4Hz' はその3ブロックの平均。
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1220_otsubo_sweep")); sys.path.insert(0, str(HERE.parent / "261130")); sys.path.insert(0, str(HERE))
import fit_models as fm
from waveform_fit import (CONDITION, SOURCE, SUBJECTS, TRIALS, RATE, C_PARAMS, load_trial, predict, source_file, vaf, model_c)


def _den(f, fn, z):
    s = 2j * np.pi * f; wn = 2 * np.pi * fn
    return s, s ** 2 / wn ** 2 + 2 * z * s / wn + 1


def model_d0(p, f, delay=False):
    K, fn, z = p[:3]; s, d = _den(f, fn, z); return K / d
def model_d1(p, f, delay=False):
    K, fn, z = p[:3]; s, d = _den(f, fn, z); return K * s / d
def model_d2(p, f, delay=False):
    K, fn, z, Tz = p[:4]; s, d = _den(f, fn, z); return K * (1 + Tz * s) / d


NEW = {
    "D0 2次低域通過": (model_d0, False, [(2, .3, .3), (2, .5, .8), (2, .2, 1.)], [0, .03, .02], [100, 3, 5], ["K", "fn", "zeta"]),
    "D1 2次帯域通過": (model_d1, False, [(5, .35, .5), (5, .2, 1.), (10, .5, .3)], [0, .03, .02], [200, 3, 5], ["Kd", "fn", "zeta"]),
    "D2 零点付き2次": (model_d2, False, [(2, .3, .3, 1.), (2, .5, .8, .5), (2, .2, 1., 3.)], [0, .03, .02, 0], [100, 3, 5, 30], ["K", "fn", "zeta", "Tz"]),
}
fm.MODELS.update(NEW)


def frf_r2(d, fn, x, delay):
    f = d.frequency_hz.to_numpy(); h = d.gain_ms.to_numpy() * np.exp(1j * np.radians(d.phase_deg.to_numpy()))
    g2 = d.coherence.clip(1e-3, 1 - 1e-3).to_numpy(); w = 1 / np.maximum((1 - g2) / (2 * g2 * fm.N_TRIALS), fm.VAR_FLOOR)
    hb = (w * h).sum() / w.sum(); hh = fn(x, f, delay)
    return 1 - (w * abs(h - hh) ** 2).sum() / (w * abs(h - hb) ** 2).sum()


def main():
    data = pd.read_csv(HERE / "frf_1cycle_8trials.csv", encoding="utf-8-sig")
    fits = {}
    for subject, d in data.groupby("subject"):
        for name in NEW:
            r = fm.fit(d, name); r["R2_frf"] = frf_r2(d, r["fn"], r["x"], r["delay"]); fits[(subject, name)] = r
        # 参考: 無駄時間つきモデルC(個人別フィット)
        r = fm.fit(d, "C  帯域通過+遅れ"); r["R2_frf"] = frf_r2(d, r["fn"], r["x"], r["delay"]); fits[(subject, "C  帯域通過+遅れ(参考)")] = r

    rows = []
    for subject, date in SUBJECTS.items():
        folder = SOURCE / f"{date}_{subject}_{CONDITION.removeprefix('study_')}_001"
        stim = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]
        time = np.arange(round(stim["duration_s"] * RATE) + 1) / RATE
        loaded = [load_trial(SOURCE, t, time, subject, date, CONDITION) for t in TRIALS]
        U = np.array([v for v, *_ in loaded]); Y = np.array([t for _, t, *_ in loaded])
        for (sj, name), r in fits.items():
            if sj != subject: continue
            P = np.array([predict(time, u, r["fn"], r["x"]) for u in U])
            blocks = {}
            for b in stim["frequency_blocks"]:
                s, e = b["analysis_interval_s"]; m = (time >= s) & (time <= e)
                blocks[b["frequency_hz"]] = np.mean([vaf(Y[k][m], P[k][m], time[m]) for k in range(len(U))])
            rows.append(dict(subject=subject, model=name, k=r["k"], AIC=round(r["AIC"], 1), BIC=round(r["BIC"], 1),
                             R2_frf=round(r["R2_frf"], 3),
                             VAF_all=round(np.mean(list(blocks.values())), 3),
                             VAF_02_04=round(np.mean([blocks[f] for f in (0.2, 0.3, 0.4)]), 3),
                             params={k: round(v, 3) for k, v in r["params"].items()}))
    t = pd.DataFrame(rows)
    t["dAIC"] = (t.AIC - t.groupby("subject").AIC.transform("min")).round(1)
    t.to_csv(HERE / "nodelay_fit_summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
