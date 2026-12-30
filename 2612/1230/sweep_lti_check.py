"""sweep の up/down 差は「系の記憶」ではなく推定法/非線形/時変のどれか?

(a) up で作った出力誤差(OE)モデルで down を予測(逆も)。自己当てはめと比べる。
(b) 全データで同定した単一LTIモデルに同じsweepを入れ、既存の局所推定を当てて
    up/down 差が「推定法だけ」でどれだけ出るかを見る。
入力: 視覚刺激速度, 出力: AP COM変位 (kishi, onishi / band2, band3)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.signal import butter, decimate, freqz, lfilter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "2611/261130"))
from plot_ap_com_sweep_response import estimate_response  # noqa: E402
from plot_grid_ap_com import OUTPUT, SOURCE, source_file  # noqa: E402

OUT = Path(__file__).parent
FS = 10.0
OUTCOL = "com_ap_minus_baseline_m"
NA, NB = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (3, 3)
TAG = f"_na{NA}nb{NB}"
SUBJECTS = ("kishi", "onishi")
BANDS = (2, 3)


def trial_name(subject, band, direction):
    summary = pd.read_csv(OUTPUT / "sweep_bode_band2_3.csv", usecols=["trial", "band", "direction"]).drop_duplicates()
    summary = summary.merge(pd.read_csv(OUTPUT / "summary.csv", usecols=["trial", "subject"]), on="trial")
    row = summary[(summary.subject == subject) & (summary.band == band) & (summary.direction == direction)]
    name, = row.trial
    return name


def load(trial):
    meta = json.loads(source_file(SOURCE / trial, "metadata.json").read_text(encoding="utf-8-sig"))
    stim = meta["stimulus"]
    d = pd.read_csv(OUTPUT / f"{trial}.csv", usecols=["t_s", "vr_ap_m_s", OUTCOL])
    d = d[(d.t_s >= -5) & (d.t_s <= stim["onset_s"] + stim["sweep_s"])].copy()
    d["vr_ap_m_s"] = d.vr_ap_m_s.fillna(0.0)
    d[OUTCOL] = d[OUTCOL].interpolate().bfill().ffill()
    f0, f1 = sorted((stim["start_frequency_hz"], stim["end_frequency_hz"]))
    sos = butter(2, [0.8 * f0, 1.25 * f1], "bandpass", fs=100, output="sos")  # 刺激帯域のみ使う
    t = d.t_s.to_numpy()[::10]
    u = decimate(sosfiltfilt(sos, d.vr_ap_m_s.to_numpy()), 10, zero_phase=True)
    y = decimate(sosfiltfilt(sos, d[OUTCOL].to_numpy()), 10, zero_phase=True)
    n = min(len(t), len(u))
    return dict(t=t[:n], u=u[:n], y=y[:n], stim=stim, name=trial)


def simulate(theta, u, nk):
    b = np.r_[np.zeros(nk), theta[:NB]]
    a = np.r_[1.0, theta[NB:]]
    return lfilter(b, a, u)


def fit_oe(records):
    """record = dict(u, y). na=NA, nb=NB, 遅れ nk はグリッド探索."""
    best = None
    for nk in range(1, 9):
        rows, tgt = [], []
        for r in records:
            u, y = r["u"], r["y"]
            for k in range(NA, len(y)):
                lag_y = [-y[k - i] for i in range(1, NA + 1)]
                lag_u = [u[k - nk - i] if k - nk - i >= 0 else 0 for i in range(NB)]
                rows.append(lag_u + lag_y); tgt.append(y[k])
        th0 = np.linalg.lstsq(np.array(rows), np.array(tgt), rcond=None)[0]

        def resid(th):
            out = []
            for r in records:
                p = simulate(th, r["u"], nk)
                if not np.all(np.isfinite(p)) or np.abs(p).max() > 1e3 * np.abs(r["y"]).max():
                    return np.full(sum(len(q["y"]) for q in records), 1e3)
                out.append(r["y"] - p)
            return np.concatenate(out)
        try:
            sol = least_squares(resid, th0, method="lm", max_nfev=400)
        except Exception:
            continue
        cost = float(np.sum(sol.fun ** 2))
        if best is None or cost < best[0]:
            best = (cost, sol.x, nk)
    return best[1], best[2]


def vaf(r, theta, nk):
    keep = r["t"] >= 0
    p = simulate(theta, r["u"], nk)
    return 100 * (1 - np.sum((r["y"][keep] - p[keep]) ** 2) / np.sum(r["y"][keep] ** 2))


def local_est(t, u, y, stim):
    d = pd.DataFrame({"t_s": t, "vr_ap_m_s": u, OUTCOL: y})
    return estimate_response(d, stim, output_column=OUTCOL)


def updown_diff_db(a, b):
    lo, hi = max(a.frequency_hz.min(), b.frequency_hz.min()), min(a.frequency_hz.max(), b.frequency_hz.max())
    f = np.linspace(lo, hi, 40)
    ga = np.interp(f, a.frequency_hz, a.gain_db); gb = np.interp(f, b.frequency_hz, b.gain_db)
    return float(np.sqrt(np.mean((ga - gb) ** 2)))


rng = np.random.default_rng(0)
vaf_rows, diff_rows = [], []
fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
fig2, axes2 = plt.subplots(4, 2, figsize=(12, 10), layout="constrained")
for i, subject in enumerate(SUBJECTS):
    for j, band in enumerate(BANDS):
        rec = {d: load(trial_name(subject, band, d)) for d in ("up", "down")}
        fit = {d: fit_oe([rec[d]]) for d in rec}
        joint = fit_oe(list(rec.values()))
        for d, o in (("up", "down"), ("down", "up")):
            vaf_rows.append(dict(subject=subject, band=band, train=d, test=o, test_self=False,
                                 vaf=vaf(rec[o], *fit[d])))
            vaf_rows.append(dict(subject=subject, band=band, train=o, test=o, test_self=True,
                                 vaf=vaf(rec[o], *fit[o])))
            vaf_rows.append(dict(subject=subject, band=band, train="joint", test=o, test_self=False,
                                 vaf=vaf(rec[o], *joint)))
        # (b) 単一LTIモデル(joint)に同じsweepを入れて局所推定
        ax = axes[i, j]
        th, nk = joint
        w, h = freqz(np.r_[np.zeros(nk), th[:NB]], np.r_[1.0, th[NB:]], worN=2048, fs=FS)
        ax.plot(w, 20 * np.log10(np.abs(h)), color="0.6", lw=3, label="LTI model |G| (up+down joint fit)")
        est = {}
        for d, ls in (("up", "-"), ("down", "-")):
            r = rec[d]
            col = "#176488" if d == "up" else "#c0572b"
            meas = local_est(r["t"], r["u"], r["y"], r["stim"])
            sim = local_est(r["t"], r["u"], simulate(th, r["u"], nk), r["stim"])
            ax.plot(meas.frequency_hz, meas.gain_db, "o-", ms=3, lw=1, color=col, label=f"measured {d}")
            ax.plot(sim.frequency_hz, sim.gain_db, "x--", ms=4, lw=1, color=col, label=f"LTI sim → estimator ({d})")
            est[d] = (meas, sim)
        fmin = min(est["up"][0].frequency_hz.min(), est["down"][0].frequency_hz.min())
        fmax = max(est["up"][0].frequency_hz.max(), est["down"][0].frequency_hz.max())
        ax.set_xlim(fmin * .95, fmax * 1.05)
        ax.set_ylim(-75, -20)
        ax.set_title(f"{subject} · band{band}"); ax.grid(alpha=.3)
        if j == 0: ax.set_ylabel("Gain [dB re 1 s] (velocity → COM displacement)")
        if i == 1: ax.set_xlabel("Frequency [Hz]")
        # ノイズ入りシミュレーション: 実測の残差を巡回シフトして加える
        diffs = []
        for _ in range(30):
            sims = {}
            for d in ("up", "down"):
                r = rec[d]
                p = simulate(th, r["u"], nk)
                e = np.roll(r["y"] - p, rng.integers(len(p)))
                sims[d] = local_est(r["t"], r["u"], p + e, r["stim"])
            diffs.append(updown_diff_db(sims["up"], sims["down"]))
        diff_rows.append(dict(subject=subject, band=band,
                              measured_updown_rms_db=updown_diff_db(est["up"][0], est["down"][0]),
                              lti_sim_noisefree_rms_db=updown_diff_db(est["up"][1], est["down"][1]),
                              lti_sim_noisy_mean_rms_db=np.mean(diffs), lti_sim_noisy_p95_rms_db=np.percentile(diffs, 95)))
        # (a) 時系列: up-model で down を予測
        for k, (tr, te) in enumerate((("up", "down"), ("down", "up"))):
            a2 = axes2[2 * i + k, j]
            r = rec[te]; p = simulate(fit[tr][0], r["u"], fit[tr][1])
            a2.plot(r["t"], r["y"] * 1e3, color="k", lw=.8, label="measured")
            a2.plot(r["t"], p * 1e3, color="#d62728", lw=.9, label=f"{tr}-model prediction")
            a2.set_xlim(0, r["t"].max())
            v_cross = vaf(r, *fit[tr]); v_self = vaf(r, *fit[te])
            a2.set_title(f"{subject} band{band}: {tr}-model → {te}   VAF {v_cross:.0f}% (self-fit {v_self:.0f}%)", fontsize=10)
            a2.set_ylabel("COM disp [mm]"); a2.grid(alpha=.3)
axes[0, 0].legend(fontsize=7, loc="lower right")
fig.suptitle("Sweep: measured vs. single-LTI simulation through the same local estimator")
axes2[0, 0].legend(fontsize=7)
fig2.suptitle("Cross prediction: output-error model fit on one sweep direction, predicting the other")
for k in (0, 1):
    axes2[3, k].set_xlabel("Time [s]")
fig.savefig(OUT / f"sweep_lti_vs_measured{TAG}.png", dpi=170)
fig2.savefig(OUT / f"sweep_cross_prediction{TAG}.png", dpi=170)
v = pd.DataFrame(vaf_rows); v.to_csv(OUT / f"sweep_lti_vaf{TAG}.csv", index=False)
dd = pd.DataFrame(diff_rows); dd.to_csv(OUT / f"sweep_lti_updown_diff{TAG}.csv", index=False)
print(v.round(1).to_string(index=False)); print(dd.round(1).to_string(index=False))
