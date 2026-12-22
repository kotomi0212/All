"""suzuki_ta・moriの周期別FRF(frf_1cycle_8trials.csv)に伝達関数モデルを当てはめ、AICで比較する。

残差は複素FRFの対数 log H = log|H| + j*phase で取り、位相は折り返し(±180°)を避けるため
 e = log(Hdata/Hmodel) の虚部を [-pi, pi) に折り返したものを使う。
重み: 8試行間コヒーレンス g2 から Var(log|H|) = Var(phase) ≈ (1-g2)/(2*g2*n), n=8 とし、下限を設ける。
モデルA : K*wn^2/(s^2+2*z*wn*s+wn^2)*exp(-s*tau)   (共振＋遅れ時間)
モデルA0: 同上でtau=0
モデルB : K*(1+Td*s)/(1+T*s)^2 * exp(-s*tau)       (進み遅れ＋遅れ時間)
モデルB0: 同上でtau=0
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
N_TRIALS = 8
VAR_FLOOR = 0.05 ** 2


def model_a(p, f, delay=True):
    K, fn, z = p[:3]
    tau = p[3] if delay else 0.0
    s = 2j * np.pi * f; wn = 2 * np.pi * fn
    return K * wn ** 2 / (s ** 2 + 2 * z * wn * s + wn ** 2) * np.exp(-s * tau)


def model_b(p, f, delay=True):
    K, Td, T = p[:3]
    tau = p[3] if delay else 0.0
    s = 2j * np.pi * f
    return K * (1 + Td * s) / (1 + T * s) ** 2 * np.exp(-s * tau)


def model_c(p, f, delay=True):
    Kd, T = p[:2]
    tau = p[2] if delay else 0.0
    s = 2j * np.pi * f
    return Kd * s / (1 + T * s) ** 2 * np.exp(-s * tau)


MODELS = {
    # name: (function, delay?, starts, lower, upper, parameter names)
    "A  共振+遅れ": (model_a, True, [(1.7, .3, .2, .3), (1.7, .4, .1, .1), (1.7, .5, .4, 1.0)], [0, .05, .02, 0], [50, 2, 2, 5], ["K", "fn", "zeta", "tau"]),
    "A0 共振": (model_a, False, [(1.7, .3, .2), (1.7, .4, .1), (1.7, .5, .4)], [0, .05, .02], [50, 2, 2], ["K", "fn", "zeta"]),
    "B  進み遅れ+遅れ": (model_b, True, [(1.7, 1., .5, .3), (1.7, 3., 1., .1), (1.7, .2, .2, 1.)], [0, 0, 0, 0], [50, 50, 50, 5], ["K", "Td", "T", "tau"]),
    "B0 進み遅れ": (model_b, False, [(1.7, 1., .5), (1.7, 3., 1.), (1.7, .2, .2)], [0, 0, 0], [50, 50, 50], ["K", "Td", "T"]),
    "C  帯域通過+遅れ": (model_c, True, [(1., .4, .2), (2., .5, .05)], [0, 0, 0], [100, 5, 5], ["Kd", "T", "tau"]),
    "C0 帯域通過": (model_c, False, [(1., .4), (2., .5)], [0, 0], [100, 5], ["Kd", "T"]),
}


def residuals(p, fn, delay, f, h, sd):
    e = np.log(h / fn(p, f, delay))
    return np.concatenate([e.real / sd, ((e.imag + np.pi) % (2 * np.pi) - np.pi) / sd])


def fit(df, name):
    fn, delay, starts, lo, hi, names = MODELS[name]
    f = df.frequency_hz.to_numpy()
    h = df.gain_ms.to_numpy() * np.exp(1j * np.radians(df.phase_deg.to_numpy()))
    g2 = df.coherence.clip(1e-3, 1 - 1e-3).to_numpy()
    sd = np.sqrt(np.maximum((1 - g2) / (2 * g2 * N_TRIALS), VAR_FLOOR))
    best = None
    for s0 in starts:
        r = least_squares(residuals, s0, bounds=(lo, hi), args=(fn, delay, f, h, sd), x_scale="jac")
        if best is None or r.cost < best.cost:
            best = r
    k = len(best.x); n = 2 * len(f); chi2 = 2 * best.cost
    return dict(model=name, params=dict(zip(names, best.x)), chi2=chi2, k=k, n=n,
                AIC=chi2 + 2 * k, BIC=chi2 + k * np.log(n), x=best.x, fn=fn, delay=delay)


def main():
    data = pd.read_csv(HERE / "frf_1cycle_8trials.csv", encoding="utf-8-sig")
    rows, fits = [], {}
    for subject, d in data.groupby("subject"):
        for name in MODELS:
            r = fit(d, name); fits[(subject, name)] = r
            rows.append(dict(subject=subject, model=name, **{k: round(v, 4) for k, v in r["params"].items()},
                             chi2=round(r["chi2"], 1), k=r["k"], AIC=round(r["AIC"], 1), BIC=round(r["BIC"], 1)))
    table = pd.DataFrame(rows)
    table["dAIC"] = table.AIC - table.groupby("subject").AIC.transform("min")
    table["dAIC"] = table.dAIC.round(1)
    table.to_csv(HERE / "fit_models_summary.csv", index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))

    # 図: 各被験者の平均FRFと全モデル曲線
    freqs = np.linspace(0.08, 0.55, 300)
    colors = {"A  共振+遅れ": "#d44c17", "A0 共振": "#e8a07f", "B  進み遅れ+遅れ": "#176a78", "B0 進み遅れ": "#7fb6bf", "C  帯域通過+遅れ": "#6a3d9a", "C0 帯域通過": "#b9a1d6"}
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), sharex=True, layout="constrained")
    for j, (subject, d) in enumerate(data.groupby("subject")):
        g = d.groupby("frequency_hz")
        h = d.gain_ms * np.exp(1j * np.radians(d.phase_deg))
        mean_h = h.groupby(d.frequency_hz).mean()
        axes[0, j].set_title(subject)
        for ax, vals in zip(axes[:, j], [d.gain_ms, d.phase_deg, d.coherence]):
            ax.plot(d.frequency_hz, vals, ".", color="#999", alpha=.6)
        axes[0, j].plot(mean_h.index, abs(mean_h), "ko", label="周期平均(複素)")
        axes[1, j].plot(mean_h.index, np.degrees(np.angle(mean_h)), "ko")
        axes[2, j].plot(g.coherence.mean().index, g.coherence.mean(), "ko")
        for name in MODELS:
            r = fits[(subject, name)]
            hm = r["fn"](r["x"], freqs, r["delay"])
            axes[0, j].plot(freqs, abs(hm), color=colors[name], label=name)
            axes[1, j].plot(freqs, np.degrees(np.angle(hm)), color=colors[name])
    axes[0, 0].set_ylabel("ゲイン [ms]"); axes[1, 0].set_ylabel("位相 [°]"); axes[2, 0].set_ylabel("コヒーレンス")
    for ax in axes[1]:
        ax.set_ylim(-190, 190); ax.axhline(0, color="#8491a0", lw=.8)
    for ax in axes[2]:
        ax.set_xlabel("周波数 [Hz]")
    axes[0, 0].legend(frameon=False, fontsize=8)
    for ax in axes.ravel():
        ax.grid(color="#dce3eb", lw=.65); ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "fit_models.png", dpi=150)


if __name__ == "__main__":
    main()
