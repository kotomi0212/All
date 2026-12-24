"""刺激速度→x̄_b(0.7 Hz LPFなし)のボード線図(ゲイン・位相・コヒーレンス)、0.1〜0.5 Hz、4人。
各試行: Mx,Fy に2 Hz LPF → x_b=(Mx-cFy)/(m_b g) → C_P^-1: x̄_b=x_b+[K_d dx_b/dt+{d²x_b/dt²-G_g x_b}(t+t_d)]/K_p (中心差分・0.7 Hz LPFなし)。
FRFは bode_1cycle.py と同じ手順: 各周波数ブロックの各周期(5周期)ごとに、全試行をまとめて H1=ΣY U*/Σ|U|²(U=刺激速度, Y=x̄_b の周波数成分、phase_windows.cycle_coefficients)。
ゲイン=|H1|[ms]、位相=arg H1、コヒーレンス=|ΣY U*|²/(Σ|U|² Σ|Y|²)(試行間)。点=周期ごとの平均(位相は円平均)、ひげ=周期間の最小〜最大(信頼区間ではない)。"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1220_otsubo_sweep")); sys.path.insert(0, str(HERE.parent / "261130"))
import cop_movie as m
from overlay import SOURCE, source_file
from phase_windows import cycle_coefficients

RATE = m.RATE
SOS2 = butter(4, 2, fs=RATE, output="sos")
KP, KD, TD, G = 10.53, 3.97, 0.155, 9.80665
TR = {"suzuki_ta": ("20261221", range(1, 11)), "mori": ("20261222", range(1, 11)),
      "otsubo": ("20261222", range(11, 19)), "seguchi": ("20261222", range(101, 109))}


def trial(s, date, t):
    folder = SOURCE / f"{date}_{s}_{m.CONDITION.removeprefix('study_')}_{t:03}"
    meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig")); assert meta["termination"] == "complete"
    dur = meta["stimulus"]["duration_s"]
    q = pd.read_csv(source_file(folder, "quest.csv")); b = pd.read_csv(source_file(folder, "combalance.csv"))
    qt, el = q.pc_mapped_time_s.to_numpy(), q.stimulus_elapsed_s.to_numpy()
    sl, off = np.polyfit(qt - qt[0], el, 1); tc = (b.pc_estimated_sample_time_s.to_numpy() - qt[0]) * sl + off
    M = meta["weight_estimate"]["body_mass_kg"]; h = meta["participant"]["height_cm"] / 100
    mb, lb, jb = .978 * M, .513 * h, .0473 * M * h ** 2
    c = -float(meta["device_parameters"]["FpAz0"]) + jb / (mb * lb) + .039 * h + lb
    tt = np.arange(np.ceil(tc[0] * RATE), np.floor(tc[-1] * RATE) + 1) / RATE
    mx, fy = (sosfiltfilt(SOS2, np.interp(tt, tc, b[k].to_numpy())) for k in ("sensor_Mx_Nm", "sensor_Fy_N"))
    x = (mx - c * fy) / (mb * G); x -= x[(tt >= -3) & (tt < -1)].mean()
    full = np.arange(-5 * RATE, round((dur + 9.5) * RATE) + 1) / RATE
    x = np.interp(full, tt, x, left=np.nan, right=np.nan)
    dt = 1 / RATE; d1 = np.gradient(x, dt); d2 = np.gradient(d1, dt); Gg = mb * G / (jb / lb + mb * lb)
    adv = np.interp(full + TD, full[1:-1], (d2 - Gg * x)[1:-1], left=np.nan, right=np.nan)
    xbar = x + (KD * d1 + adv) / KP
    time = np.arange(round(dur * RATE) + 1) / RATE
    return time, np.interp(time, el, q.ap_velocity_m_s.to_numpy(), left=0), np.interp(time, full, xbar), meta["stimulus"]


rows = []
for s, (date, trials) in TR.items():
    loaded = [trial(s, date, t) for t in trials]
    time, stim = loaded[0][0], loaded[0][3]
    vel = np.array([l[1] for l in loaded]); y = np.array([l[2] for l in loaded]); assert np.isfinite(vel).all() and np.isfinite(y).all()
    for block in stim["frequency_blocks"]:
        coeff = np.array([cycle_coefficients(time, v, t, block) for v, t in zip(vel, y)])
        u, yy = coeff[..., 0], coeff[..., 1]
        for c in range(u.shape[1]):
            yu = (yy[:, c] * u[:, c].conj()).sum(); uu = (abs(u[:, c]) ** 2).sum(); yy2 = (abs(yy[:, c]) ** 2).sum(); H = yu / uu
            rows.append(dict(subject=s, n_trials=len(trials), frequency_hz=block["frequency_hz"], cycle=c + 1,
                             gain_ms=1000 * abs(H), phase_deg=np.degrees(np.angle(H)), coherence=abs(yu) ** 2 / (uu * yy2)))
data = pd.DataFrame(rows); data.to_csv(HERE / "xbar_bode_frf.csv", index=False, float_format="%.9g", encoding="utf-8-sig")
freqs = sorted(data.frequency_hz.unique()); SUBJ = list(TR)
metrics = [("gain_ms", "ゲイン（x̄_b／刺激速度）[ms]"), ("phase_deg", "位相 [°]"), ("coherence", "コヒーレンス（試行間）")]
fig, axes = plt.subplots(3, 1, figsize=(7, 9), sharex=True, layout="constrained")
for ax, (col, label) in zip(axes, metrics):
    for k, s in enumerate(SUBJ):
        pos = [f * (1 + 1.6 * (k - 1.5) * 0.012) for f in freqs]
        vals = [data[(data.subject == s) & (data.frequency_hz == f)][col].to_numpy() for f in freqs]
        mean = [np.degrees(np.angle(np.exp(1j * np.radians(v)).mean())) if col == "phase_deg" else v.mean() for v in vals]
        wrap = [mm + (v - mm + 180) % 360 - 180 if col == "phase_deg" else v for mm, v in zip(mean, vals)]
        ax.errorbar(pos, mean, yerr=[[mm - w.min() for mm, w in zip(mean, wrap)], [w.max() - mm for mm, w in zip(mean, wrap)]],
                    fmt="o-", color=m.COL[s], capsize=4, lw=1.4, ms=5, label=s)
    ax.set_xscale("log"); ax.set_ylabel(label); ax.grid(color="#dce3eb", lw=.65, which="both"); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
    if col == "phase_deg": ax.axhline(0, color="#8491a0", lw=.8)
    elif col == "coherence": ax.set_ylim(0, 1.05)
    else: ax.set_ylim(0, None)
axes[-1].set_xticks(freqs, [f"{f:g}" for f in freqs]); axes[-1].minorticks_off(); axes[-1].set_xlabel("周波数 [Hz]")
axes[-1].set_xlim(min(freqs) * .85, max(freqs) * 1.18); axes[0].legend(frameon=False)
plt.rcParams["svg.fonttype"] = "none"
fig.savefig(HERE / "xbar_bode.png", dpi=130); fig.savefig(HERE / "xbar_bode.svg")
print(data.groupby(["subject", "frequency_hz"])[["gain_ms", "phase_deg", "coherence"]].mean().round(2).to_string())
