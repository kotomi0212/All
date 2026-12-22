"""予備②(0.2→0.4 Hz, 各5周期)の刺激波形(変位・速度・瞬時周波数)。
research_sync/waveform.js の evaluateVelocitySine と同じ式をPythonで再現して描く。"""
import sys
from pathlib import Path
from math import pi
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "research_sync"))
from experiment_stimuli import PROFILES

plt.rcParams.update({"font.family": ["Yu Gothic", "Meiryo", "sans-serif"], "svg.fonttype": "path", "axes.unicode_minus": False})
c = PROFILES["study_pilot_ap_0.2_0.4hz_sweep_20cm_s_5cycles_up"]
V = c["velocity_amplitude_m_s"]
GL = np.polynomial.legendre.leggauss(16)

def build():
    segs, x, phase = [], c["initial_position_m"], c["initial_phase_rad"]
    blocks = c["frequency_blocks"]
    for i, b in enumerate(blocks):
        s, e = b["analysis_interval_s"]; f = b["frequency_hz"]; w = 2 * pi * f; x0, p0 = x, phase
        segs.append((s, e, lambda u, x0=x0, p0=p0, w=w, f=f: (x0 + V / w * (np.cos(p0) - np.cos(p0 + w * u)), V * np.sin(p0 + w * u), V * w * np.cos(p0 + w * u), f)))
        if i + 1 < len(blocks):
            n = blocks[i + 1]; s2 = n["analysis_interval_s"][0]; f1 = n["frequency_hz"]
            d = s2 - e; delta = f1 - f; mean = (f + f1) / 2; k = pi / d
            ph = lambda u, p0=phase, mean=mean, delta=delta, k=k: p0 + 2 * pi * (mean * u - delta * np.sin(k * u) / (2 * k))
            def st(u, x0=x, ph=ph, mean=mean, delta=delta, k=k):
                half = u / 2
                nodes, weights = GL
                integ = sum(wt * np.sin(ph(half * (1 + nd))) for nd, wt in zip(nodes, weights))
                fr = mean - delta * np.cos(k * u) / 2
                return x0 + V * half * integ, V * np.sin(ph(u)), V * 2 * pi * fr * np.cos(ph(u)), fr
            segs.append((e, s2, st))
            x = st(d)[0]; phase = phase + 2 * pi * mean * d
    return segs

segs = build()
t = np.linspace(0, c["duration_s"] - 1e-6, 6001)
X = np.zeros_like(t); Vv = np.zeros_like(t); A = np.zeros_like(t); F = np.zeros_like(t)
for i, ti in enumerate(t):
    for s, e, fn in segs:
        if ti < e or (s, e, fn) is segs[-1]:
            X[i], Vv[i], A[i], F[i] = fn(ti - s); break
trans = c["transition_intervals_s"]
fig, ax = plt.subplots(4, 1, figsize=(9, 9), sharex=True, layout="constrained")
for a, y, lab in zip(ax, (X * 100, Vv * 100, A, F), ("変位 [cm]", "速度 [cm/s]", "加速度 [m/s²]", "瞬時周波数 [Hz]")):
    for s, e in trans:
        a.axvspan(s, e, color="#e9edf2", zorder=0)
    a.plot(t, y, color="#176a78", lw=1.4); a.set_ylabel(lab)
    a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color="#dce3eb", lw=.6)
ax[1].axhline(0, color="#8491a0", lw=.6); ax[2].axhline(0, color="#8491a0", lw=.6); ax[3].set_ylim(.15, .45)
ax[3].set_xlabel("時間 [s]"); ax[3].set_xlim(0, c["duration_s"])
for ext in ("svg", "png"):
    fig.savefig(HERE / f"pilot2_0.2to0.4_waveform.{ext}", dpi=160)
print("max|a|", abs(A).max(), "duration", c["duration_s"], "x range", X.min(), X.max(), "v max", abs(Vv).max())
