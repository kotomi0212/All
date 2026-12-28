"""点群室: 視覚刺激速度に対する応答(ドリフト除去後の AP 位置)のゲインと位相差。
ゲイン = 応答振幅[mm] / 刺激速度振幅[cm/s],  位相差 = φ刺激 − φ応答 (正 = 応答が遅れ)
各周波数ブロック(metadata の frequency_blocks.analysis_interval_s)内で、刺激周波数の正弦+定数+線形項を最小二乗当てはめ。"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import dotroom_cop as m

OUT = m.HERE / "dotroom"
MARK = {"sine0.2": ("s", "単一正弦 0.2/0.4 Hz"), "sine0.4": ("s", None), "sweep0.2-0.4": ("^", "スイープ 0.2→0.4 Hz"), "sweep0.1-0.5": ("o", "スイープ 0.1→0.5 Hz")}
COL = {"sine0.2": "#176a78", "sine0.4": "#176a78", "sweep0.2-0.4": "#d44c17", "sweep0.1-0.5": "#7b5ea7"}


def fit(t, x, f):
    """x ≈ A cos(2πft+φ) + c + d t  → (A, φ[rad])"""
    w = 2 * np.pi * f
    M = np.c_[np.cos(w * t), np.sin(w * t), np.ones_like(t), t - t.mean()]
    a, b = np.linalg.lstsq(M, x, rcond=None)[0][:2]
    return np.hypot(a, b), np.arctan2(-b, a)


def blocks(subj, date, cond, n):
    fo = m.SAVED / f"{date}_{subj}_{cond}_{n:03}"
    return json.loads((fo / f"{fo.name}_metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]["frequency_blocks"]


def collect():
    rows = []
    for key, name, stim, subs in m.CONDS:
        for s, (date, cond, trs) in subs.items():
            for n in trs:
                d = m.load(s, date, cond, n)
                if not d: continue
                fb = blocks(s, date, cond, n)
                for sig in ("cop", "com"):
                    y = (d["ap2"] - d["ap_drift"]) if sig == "cop" else (d["com2"] - d["com_drift"])
                    for blk in fb:
                        f0, (a, b) = blk["frequency_hz"], blk["analysis_interval_s"]
                        k = (d["t"] >= a) & (d["t"] <= b)
                        Ar, pr = fit(d["t"][k], y[k], f0); As, ps = fit(d["t"][k], d["vel"][k], f0)
                        dph = np.degrees(np.angle(np.exp(1j * (ps - pr))))   # 刺激−応答, ±180に折返し
                        rows.append(dict(cond=key, subject=s, trial=n, signal=sig, freq_hz=f0, block_s=f"{a:.1f}-{b:.1f}",
                                         resp_amp_mm=Ar, stim_amp_cm_s=As, gain_mm_per_cm_s=Ar / As, phase_diff_deg=dph))
    return pd.DataFrame(rows)


def cmean(deg):
    return np.degrees(np.angle(np.exp(1j * np.radians(deg)).mean()))


def plot(df, sig, path):
    d = df[df.signal == sig]; subs = list(m.LABEL)
    subs = [s for s in subs if s in set(d.subject)]
    fig, ax = plt.subplots(2, len(subs), figsize=(4.2 * len(subs), 7.2), sharex=True, squeeze=False)
    gmax = 1.1 * d.gain_mm_per_cm_s.max()
    for j, s in enumerate(subs):
        for key in d[d.subject == s].cond.unique():
            q = d[(d.subject == s) & (d.cond == key)]; mk = MARK[key][0]; c = COL[key]
            for i, col in enumerate(("gain_mm_per_cm_s", "phase_diff_deg")):
                ax[i, j].plot(q.freq_hz, q[col], mk, c=c, ms=4, alpha=.35, mfc="none")
            g = q.groupby("freq_hz")
            f = np.array(sorted(q.freq_hz.unique()))
            ax[0, j].plot(f, [g.get_group(x).gain_mm_per_cm_s.median() for x in f], mk + "-", c=c, lw=1.3, ms=6, label=MARK[key][1] or "_")
            ax[1, j].plot(f, [cmean(g.get_group(x).phase_diff_deg.to_numpy()) for x in f], mk + "-", c=c, lw=1.3, ms=6)
        ax[0, j].set_title(m.LABEL[s], fontsize=11, loc="left", color="#176a78", weight="bold")
        ax[0, j].set_ylim(0, gmax); ax[1, j].set_ylim(-190, 190); ax[1, j].set_yticks([-180, -90, 0, 90, 180])
        ax[1, j].axhline(0, c="#ccc", lw=.6, zorder=0); ax[0, j].set_xlim(.05, .55)
        ax[1, j].set_xlabel("刺激周波数 [Hz]"); ax[0, j].legend(fontsize=7, loc="upper right")
        for i in (0, 1): ax[i, j].tick_params(labelsize=8)
    ax[0, 0].set_ylabel(f"ゲイン  {sig.upper()}AP振幅 / 刺激速度振幅\n[mm / (cm/s)]"); ax[1, 0].set_ylabel("位相差 [deg]\n刺激 − 応答（正＝応答が遅れ）")
    fig.suptitle(f"視覚刺激速度に対する {sig.upper()} AP（ドリフト除去後）のゲインと位相差  |  点群室", x=.01, ha="left", fontsize=13)
    fig.text(.01, .005, "薄い○△□=各試行、太線=被験者内の中央値(位相は円平均)。各周波数ブロックの区間内で、刺激周波数の正弦を最小二乗で当てはめ(定数+線形項を同時に推定)。"
             "応答=2 Hz LPF−0.05 Hz LPF の位置。位置と速度を比べるため、純粋な位置追従でも位相差は約±90°になる点に注意。", fontsize=8, color="#666", va="bottom")
    fig.tight_layout(rect=(0, .03, 1, .96)); m.save(fig, path, 140); plt.close(fig)


if __name__ == "__main__":
    df = collect(); df.to_csv(m.HERE / "gain_phase.csv", index=False, encoding="utf-8-sig")
    for sig in ("cop", "com"): plot(df, sig, OUT / f"{sig}_gain_phase.png")
    print(df.groupby(["signal", "subject", "cond", "freq_hz"])[["gain_mm_per_cm_s", "phase_diff_deg"]].median().round(2).to_string())
