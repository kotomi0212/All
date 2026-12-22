"""スイープ全体(定常ブロック+周波数遷移区間)の窓つき局所FRF。

手順: 刺激速度 u(t) とそのヒルベルト変換 uq(t) を作り、窓(中心時刻の瞬時周波数での1周期長)ごとに
  y ≈ c0 + c1 (t - tc) + a u + b uq   を8試行まとめて最小二乗し、H = a - j b (y = Re[H (u + j uq)])
ゲイン=1000|H| [ms], 位相=arg H。窓内R^2 = 定数・トレンド除去後のyのうち回帰で説明される割合(8試行プール)。
遷移区間では窓内で周波数が変わる(窓が長い低周波側ほど顕著)ため、値は窓内の周波数の平均的な応答になる。窓は重なる(ステップ=1/4周期)。
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import hilbert
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1220_otsubo_sweep")); sys.path.insert(0, str(HERE.parent / "261130")); sys.path.insert(0, str(HERE))
from waveform_fit import CONDITION, SOURCE, RATE, load_trial, source_file

SUBJ = {"suzuki_ta": ("20261221", range(1, 9)), "mori": ("20261222", range(1, 9)),
        "otsubo": ("20261222", range(11, 19)), "seguchi": ("20261222", range(101, 109))}


def sliding(U, Y, time, stim):
    ref = U.mean(0); an = hilbert(ref); ph = np.unwrap(np.angle(an))
    k = round(RATE)  # 1 s の移動平均で瞬時周波数を平滑化
    finst = np.convolve(np.gradient(ph, time) / (2 * np.pi), np.ones(k) / k, mode="same")
    Uq = np.imag(np.array([hilbert(u) for u in U]))
    blocks = [b["analysis_interval_s"] for b in stim["frequency_blocks"]]
    rows = []; tc = 0.0; T = time[-1]
    while True:
        # 窓長 = 中心での瞬時周波数の1周期 (中心を粗く進めて再計算)
        i = min(np.searchsorted(time, tc), len(time) - 1); f = finst[i]
        if f < 0.05 or f > 0.6: tc += 0.5; 
        else:
            L = 1 / f; s0, s1 = tc - L / 2, tc + L / 2
            if s1 > T: break
            if s0 >= 0:
                m = (time >= s0) & (time <= s1); t = time[m] - tc
                A = np.zeros((4, 4)); B = np.zeros(4); yy = 0.0; n = 0
                Xs = []
                for k in range(len(U)):
                    X = np.column_stack([np.ones_like(t), t, U[k][m], Uq[k][m]]); y = Y[k][m]
                    A += X.T @ X; B += X.T @ y; Xs.append((X, y))
                coef = np.linalg.solve(A, B)
                res = sum(((y - X @ coef) ** 2).sum() for X, y in Xs)
                tot = sum(((y - X[:, :2] @ np.linalg.lstsq(X[:, :2], y, rcond=None)[0]) ** 2).sum() for X, y in Xs)
                H = coef[2] - 1j * coef[3]
                steady = any(s0 >= b0 - 1e-9 and s1 <= b1 + 1e-9 for b0, b1 in blocks)
                rows.append(dict(t_center=tc, f_inst=f, gain_ms=1000 * abs(H), phase_deg=np.degrees(np.angle(H)), r2=1 - res / tot, steady=steady))
            tc += 0.25 / f
    return pd.DataFrame(rows)


def main():
    out = []
    for subject, (date, trials) in SUBJ.items():
        folder = SOURCE / f"{date}_{subject}_{CONDITION.removeprefix('study_')}_{trials[0]:03}"
        stim = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]
        time = np.arange(round(stim["duration_s"] * RATE) + 1) / RATE
        loaded = [load_trial(SOURCE, t, time, subject, date, CONDITION) for t in trials]
        U = np.array([v for v, *_ in loaded]); Y = np.array([t for _, t, *_ in loaded])
        d = sliding(U, Y, time, stim); d.insert(0, "subject", subject); out.append(d)
    d = pd.concat(out); d.to_csv(HERE / "sliding_frf.csv", index=False, float_format="%.6g", encoding="utf-8-sig")
    print(d.groupby(["subject", "steady"]).size().unstack())
    # 検証: 定常窓(0.3 Hz付近)の中央値 vs 周期別FRFの平均
    ref = pd.concat([pd.read_csv(HERE / "frf_1cycle_8trials.csv", encoding="utf-8-sig"), pd.read_csv(HERE / "frf_1cycle_8trials_otsubo_seguchi.csv", encoding="utf-8-sig")])
    for s in SUBJ:
        w = d[(d.subject == s) & d.steady & (abs(d.f_inst - 0.3) < 0.01)]
        r = ref[(ref.subject == s) & (ref.frequency_hz == 0.3)]
        print(s, "窓(0.3Hz,定常) gain %.2f phase %.1f | 周期別 gain %.2f phase %.1f" % (w.gain_ms.mean(), np.degrees(np.angle(np.exp(1j * np.radians(w.phase_deg)).mean())), r.gain_ms.mean(), np.degrees(np.angle(np.exp(1j * np.radians(r.phase_deg)).mean()))))


if __name__ == "__main__":
    main()
