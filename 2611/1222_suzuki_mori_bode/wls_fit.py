"""周期平均(各周波数1点=5点/人)への重み付き最小二乗(WLS)。重み=1/(平均の標準誤差)^2 を実測の周期間ばらつきから作る。

各周波数の5周期から: 平均ln(ゲイン)・位相の円平均、およびそれぞれの標準誤差 SE = SD(ddof=1)/sqrt(5)
  (位相のSDは円平均からの差を[-pi,pi)に折り返して計算)。
残差: Re = [ln|H| - ln|Hhat|]/SE_lng, Im = wrap(phase - phase_hat)/SE_phase   →  chi2 = sum(残差^2)  (n=2×5=10)
コヒーレンスは使わない。AIC=chi2+2k, AICc=AIC+2k(k+1)/(n-k-1), BIC=chi2+k ln n。
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fit_models as fm
import nodelay_fit  # D0, D1, D2 を登録

data = pd.concat([pd.read_csv(HERE / "frf_1cycle_8trials.csv", encoding="utf-8-sig"),
                  pd.read_csv(HERE / "frf_1cycle_8trials_otsubo_seguchi.csv", encoding="utf-8-sig")])
wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi


def summarize(d):
    rows = []
    for f, g in d.groupby("frequency_hz"):
        lg = np.log(g.gain_ms.to_numpy()); ph = np.radians(g.phase_deg.to_numpy()); n = len(g)
        pm = np.angle(np.exp(1j * ph).mean()); dev = wrap(ph - pm)
        rows.append(dict(f=f, lng=lg.mean(), ph=pm, se_lng=lg.std(ddof=1) / np.sqrt(n), se_ph=dev.std(ddof=1) / np.sqrt(n), n=n))
    return pd.DataFrame(rows)


def residuals(p, fn, delay, s):
    e = np.log(np.exp(s.lng.to_numpy() + 1j * s.ph.to_numpy()) / fn(p, s.f.to_numpy(), delay))
    return np.concatenate([e.real / s.se_lng.to_numpy(), wrap(e.imag) / s.se_ph.to_numpy()])


def fit(s, name):
    fn, delay, starts, lo, hi, names = fm.MODELS[name]; best = None
    for s0 in starts:
        r = least_squares(residuals, s0, bounds=(lo, hi), args=(fn, delay, s), x_scale="jac")
        if best is None or r.cost < best.cost: best = r
    return best, fn, delay, names


def main():
    out, se_rows = [], []
    for sub in ["suzuki_ta", "mori", "otsubo", "seguchi"]:
        s = summarize(data[data.subject == sub]); se_rows.append(s.assign(subject=sub))
        for name in fm.MODELS:
            r, fn, delay, names = fit(s, name); k, n = len(r.x), 2 * len(s); chi2 = 2 * r.cost
            out.append(dict(subject=sub, model=name, delay=delay, k=k, n=n, chi2=chi2, AIC=chi2 + 2 * k,
                            AICc=chi2 + 2 * k + (2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else np.nan), BIC=chi2 + k * np.log(n), **dict(zip(names, r.x))))
    t = pd.DataFrame(out)
    for c in ("AIC", "AICc", "BIC"): t["d" + c] = t[c] - t.groupby("subject")[c].transform("min")
    t.round(3).to_csv(HERE / "wls_fit_all.csv", index=False, encoding="utf-8-sig")
    pd.concat(se_rows).round(4).to_csv(HERE / "wls_inputs.csv", index=False, encoding="utf-8-sig")
    cols = ["suzuki_ta", "mori", "otsubo", "seguchi"]
    allse = pd.concat(se_rows); print("SE最小/最大: ln gain %.3f/%.3f, phase[rad] %.3f/%.3f" % (allse.se_lng.min(), allse.se_lng.max(), allse.se_ph.min(), allse.se_ph.max()))
    for c in ("dAIC", "dAICc", "dBIC"):
        print(c); print(t.pivot(index="model", columns="subject", values=c).reindex(list(fm.MODELS))[cols].round(1).to_string())
    print("chi2"); print(t.pivot(index="model", columns="subject", values="chi2").reindex(list(fm.MODELS))[cols].round(1).to_string())
    print(t[t.model.str.startswith("D2")][["subject", "chi2", "K", "fn", "zeta", "Tz"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
