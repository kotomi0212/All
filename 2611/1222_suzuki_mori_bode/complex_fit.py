"""D2を、複素FRFの目的関数(WLS/GLS)で当てはめ、他の目的関数と比較する。5周期ぶんの複素FRFを周波数ごとに集約。"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
HERE = Path(__file__).resolve().parent
data = pd.concat([pd.read_csv(HERE/"frf_1cycle_8trials.csv", encoding="utf-8-sig"), pd.read_csv(HERE/"frf_1cycle_8trials_otsubo_seguchi.csv", encoding="utf-8-sig")])
data["H"] = data.gain_ms*np.exp(1j*np.radians(data.phase_deg))
def d2(p, f):
    K, fn, z, Tz = p; s = 2j*np.pi*f; wn = 2*np.pi*fn
    return K*(1+Tz*s)/(s**2/wn**2+2*z*s/wn+1)
lo, hi = [0.01, .05, .05, .01], [50, 1, 3, 20]
STARTS = [[2, .3, .5, 1], [1, .25, .2, 1], [3, .4, 1, 2]]
def wrap(x): return (x+np.pi)%(2*np.pi)-np.pi
def run(g, method):
    f = np.array(sorted(g.frequency_hz.unique())); rows = []
    for fr in f:
        h = g[g.frequency_hz == fr].H.to_numpy(); m = h.mean(); X = np.c_[h.real, h.imag]; S = np.cov(X.T, ddof=1)/len(h)
        rows.append((m, S, np.log(abs(h)).mean(), np.log(abs(h)).std(ddof=1)/np.sqrt(len(h)),
                     np.angle(np.exp(1j*np.angle(h)).mean()), np.sqrt(-2*np.log(abs(np.exp(1j*np.angle(h)).mean())))/np.sqrt(len(h))))
    def res(p):
        out = []
        for fr, (m, S, lg, sl, ph, sp) in zip(f, rows):
            hm = d2(p, fr)
            if method == "ln-gain/phase WLS":
                out += [(lg-np.log(abs(hm)))/sl, wrap(ph-np.angle(hm))/sp]
            elif method == "complex WLS":
                v = np.trace(S)/2; out += [(m-hm).real/np.sqrt(v), (m-hm).imag/np.sqrt(v)]
            elif method == "complex GLS":
                e = np.array([(m-hm).real, (m-hm).imag]); L = np.linalg.cholesky(np.linalg.inv(S)); out += list(L.T@e)
            elif method == "complex unweighted":
                out += [(m-hm).real, (m-hm).imag]
        return np.array(out)
    best = min((least_squares(res, x0, bounds=(lo, hi), x_scale="jac") for x0 in STARTS), key=lambda r: r.cost)
    return best.x, 2*best.cost
out = []
for sub, g in data.groupby("subject"):
    for m in ["ln-gain/phase WLS", "complex WLS", "complex GLS", "complex unweighted"]:
        x, c2 = run(g, m); out.append(dict(subject=sub, method=m, chi2=c2, K=x[0], fn=x[1], zeta=x[2], Tz=x[3]))
df = pd.DataFrame(out); df.to_csv(HERE/"complex_fit_d2.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200); print(df.round(3).to_string())
