"""モデルC(帯域通過+遅れ時間) Kd*s/(1+T*s)^2*exp(-s*tau) を2人同時に当てはめ、どのパラメータを個人別にするかをAICで比べる。"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from fit_models import model_c, residuals, N_TRIALS, VAR_FLOOR

HERE = Path(__file__).resolve().parent
data = pd.read_csv(HERE / "frf_1cycle_8trials.csv", encoding="utf-8-sig")
subs = sorted(data.subject.unique())
prep = {}
for s, d in data.groupby("subject"):
    g2 = d.coherence.clip(1e-3, 1 - 1e-3).to_numpy()
    prep[s] = (d.frequency_hz.to_numpy(), d.gain_ms.to_numpy() * np.exp(1j * np.radians(d.phase_deg.to_numpy())),
               np.sqrt(np.maximum((1 - g2) / (2 * g2 * N_TRIALS), VAR_FLOOR)))

def unpack(x, indiv):
    # x = [Kd(.), T(.), tau(.)]、個人別なら人数分、共通なら1個
    out, i = [], 0
    for name in ("Kd", "T", "tau"):
        n = len(subs) if name in indiv else 1
        out.append(x[i:i + n]); i += n
    return out

def res(x, indiv):
    Kd, T, tau = unpack(x, indiv); r = []
    for j, s in enumerate(subs):
        f, h, sd = prep[s]
        p = [Kd[j if len(Kd) > 1 else 0], T[j if len(T) > 1 else 0], tau[j if len(tau) > 1 else 0]]
        r.append(residuals(p, model_c, True, f, h, sd))
    return np.concatenate(r)

rows = []
for label, indiv in [("全て共通", ()), ("Kdのみ個人別", ("Kd",)), ("Tのみ個人別", ("T",)), ("tauのみ個人別", ("tau",)),
                     ("Kd,T個人別(tau共通)", ("Kd", "T")), ("Kd,tau個人別(T共通)", ("Kd", "tau")), ("T,tau個人別(Kd共通)", ("T", "tau")),
                     ("全て個人別", ("Kd", "T", "tau"))]:
    n = [len(subs) if k in indiv else 1 for k in ("Kd", "T", "tau")]
    best = None
    for k0 in (3, 6, 10):
        for T0 in (.3, .8):
            for t0 in (.05, .25):
                x0 = np.concatenate([[k0] * n[0], [T0] * n[1], [t0] * n[2]])
                r = least_squares(res, x0, bounds=(0, np.r_[[100] * n[0], [5] * n[1], [3] * n[2]]), args=(indiv,), x_scale="jac")
                if best is None or r.cost < best.cost: best = r
    k = len(best.x); chi2 = 2 * best.cost; nobs = len(best.fun)
    Kd, T, tau = unpack(best.x, indiv)
    rows.append(dict(model=label, k=k, chi2=round(chi2, 1), AIC=round(chi2 + 2 * k, 1), BIC=round(chi2 + k * np.log(nobs), 1),
                     Kd=np.round(Kd, 2).tolist(), T=np.round(T, 3).tolist(), tau=np.round(tau, 3).tolist()))
t = pd.DataFrame(rows); t["dAIC"] = (t.AIC - t.AIC.min()).round(1)
t.to_csv(HERE / "joint_fit_c_summary.csv", index=False, encoding="utf-8-sig")
print("subjects order:", subs); print(t.to_string(index=False))
