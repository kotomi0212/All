"""被験者1(mura)の視覚刺激(AP速度正弦 20 cm/s, 0.2 Hz・0.4 Hz 各15周期)中のCOP(AP)について5種の図を出す。
  1 COP軌跡(ML-AP)  2 COP変位の生波形  3 生波形+0.05 Hzトレンド  4 FFT振幅(0〜1 Hz)  5 トレンド除去波形
解析区間は刺激開始(0 s)〜刺激終了。ゼロ点補正は刺激開始前(-3〜-1 s)の平均を引く。代表1試行ずつ(0.2 Hz=試行1, 0.4 Hz=試行6)."""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SAVED = HERE.parents[1] / "research_sync" / "recordings" / "saved"
OUT = HERE / "mura_visual_cop"
OUT.mkdir(exist_ok=True)
RATE = 100
ORANGE, NAVY = "#bc641c", "#123c6d"
plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
CASES = [("0.2", "20261220_mura_pilot_ap_single_sine_20cm_s_0.2hz_15cycles_001", 1),
         ("0.4", "20261220_mura_pilot_ap_single_sine_20cm_s_0.4hz_15cycles_006", 6)]


def load(name):
    f = SAVED / name
    meta = json.loads((f / f"{name}_metadata.json").read_text(encoding="utf-8-sig"))
    q = pd.read_csv(f / f"{name}_quest.csv")
    b = pd.read_csv(f / f"{name}_combalance.csv")
    qt, el = q.pc_mapped_time_s.to_numpy(), q.stimulus_elapsed_s.to_numpy()
    sl, off = np.polyfit(qt - qt[0], el, 1)
    t = (b.pc_estimated_sample_time_s.to_numpy() - qt[0]) * sl + off
    ob = -float(meta["device_parameters"]["FpAz0"])
    fz = b.sensor_Fz_N.to_numpy()
    ap = 1000 * (b.sensor_Mx_Nm - ob * b.sensor_Fy_N).to_numpy() / fz
    ml = 1000 * (b.sensor_My_Nm + ob * b.sensor_Fx_N).to_numpy() / fz
    g = np.arange(np.ceil(t[0] * RATE), np.floor(t[-1] * RATE) + 1) / RATE
    ap, ml = np.interp(g, t, ap), np.interp(g, t, ml)
    z = (g >= -3) & (g < -1)
    return g, ap - ap[z].mean(), ml - ml[z].mean(), meta["stimulus"]["duration_s"]


sos_tr = butter(4, 0.05, btype="low", fs=RATE, output="sos")
for hz, name, trial in CASES:
    g, ap, ml, dur = load(name)
    k = (g >= 0) & (g <= dur)
    t, x, y = g[k], ap[k], ml[k]
    trend = sosfiltfilt(sos_tr, x, padlen=len(x) - 1)
    tag = f"被験者1 {hz} Hz視覚刺激(試行{trial}, {dur:g} s)"
    base = OUT / f"mura_vis{hz.replace('.', 'p')}hz"

    def save(fig, n):
        for e in ("png", "svg"):
            fig.savefig(f"{base}_{n}.{e}", dpi=160)
        plt.close(fig)

    # 1 軌跡
    fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
    ax.plot(y, x, lw=.6, color=ORANGE)
    ax.plot(0, 0, "+", color="red", ms=12, mew=2, label="原点(刺激前-3〜-1 sの平均)")
    lim = 1.05 * max(abs(x).max(), abs(y).max())
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal",
           xlabel="COP 左右(ML) [mm]", ylabel="COP 前後(AP) [mm]")
    ax.grid(alpha=.3); ax.legend(loc="upper right")
    ax.set_title(f"{tag} COP軌跡")
    save(fig, "1_trajectory")

    def wave(ylab_title, n, series, ylim=None):
        fig, ax = plt.subplots(figsize=(13, 4), layout="constrained")
        for yy, kw in series:
            ax.plot(t, yy, **kw)
        ax.set(xlabel="刺激開始からの時間 [s]", ylabel="COP変位(AP) [mm]", xlim=(0, dur))
        ax.grid(alpha=.3)
        if any("label" in kw for _, kw in series):
            ax.legend(loc="lower right")
        fig.suptitle(f"{tag} {ylab_title}", fontsize=13)
        save(fig, n)

    wave("COP変位の生波形(刺激前の平均でゼロ点補正)", "2_raw", [(x, dict(lw=.7, color=ORANGE))])
    wave("COP変位の生波形に0.05 Hzトレンドを重ねる", "3_raw_trend",
         [(x, dict(lw=.7, color=ORANGE, label="COP変位(生波形)")),
          (trend, dict(lw=2.2, color=NAVY, label="0.05 Hzトレンド(4次ローパス・ゼロ位相)"))])
    # 4 FFT
    fig, ax = plt.subplots(figsize=(6.5, 6.5), layout="constrained")
    xm = x - x.mean()
    w = np.hanning(len(xm))
    ax.plot(np.fft.rfftfreq(len(xm), 1 / RATE), np.abs(np.fft.rfft(xm * w)) * 2 / w.sum(), lw=1.2, color=ORANGE)
    ax.axvline(float(hz), color="#637280", lw=.8, ls="--")
    ax.set(xlabel="周波数 [Hz]", ylabel="振幅ゲイン [mm]", xlim=(0, 1))
    ax.grid(alpha=.3)
    ax.set_title(f"{tag}\nCOP変位のFFT振幅(ハン窓・平均除去・ハイパスなし)\n破線=刺激周波数", fontsize=10)
    save(fig, "4_fft")
    wave("COP変位から0.05 Hzトレンドを除去(生波形 − 0.05 Hzトレンド)", "5_detrended",
         [(x - trend, dict(lw=.7, color=ORANGE))])
    print(hz, name, len(t), dur, "AP範囲", round(np.ptp(x), 1), "ML範囲", round(np.ptp(y), 1))
