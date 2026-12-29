"""mura(被験者1) 0.2 Hz正弦(20 cm/s, 15周期)5試行のCOP前後方向: 波形とFFT(0〜80秒)"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
OUT = Path(__file__).parent
SAVED = Path(__file__).resolve().parents[2] / "research_sync/recordings/saved"
FS = 100.0

def load(n):
    d = SAVED / f"20261220_mura_pilot_ap_single_sine_20cm_s_0.2hz_15cycles_{n:03d}"
    c = pd.read_csv(next(d.glob("*combalance.csv"))); q = pd.read_csv(next(d.glob("*quest.csv")))
    t0, t1 = q.pc_mapped_time_s.iloc[0], q.pc_mapped_time_s.iloc[-1]
    c = c[(c.pc_estimated_sample_time_s >= t0) & (c.pc_estimated_sample_time_s <= t1)]
    cop = -c.sensor_Mx_Nm.to_numpy() / c.sensor_Fz_N.to_numpy() * 1000
    cop = cop[:int(80 * FS)]   # 80秒以降は切り捨て
    return cop - cop.mean()

if __name__ == "__main__":
    fig, ax = plt.subplots(2, 1, figsize=(11, 8))
    for i, n in enumerate(range(1, 6)):
        x = load(n); col = plt.cm.viridis(i / 4.5)
        w = np.hanning(len(x)); f = np.fft.rfftfreq(len(x), 1/FS); a = np.abs(np.fft.rfft(x * w)) * 2 / w.sum()
        ax[0].plot(np.arange(len(x)) / FS, x, color=col, lw=.9, label=f"試行{n}")
        ax[1].plot(f, a, color=col, lw=1, label=f"試行{n}")
        k = np.argmin(abs(f - 0.2)); m = f > .02
        print(f"試行{n}: n={len(x)} ({len(x)/FS:.1f}s) SD={x.std():.2f} mm, 0.2Hz近傍 {f[k]:.3f}Hz 振幅 {a[k-1:k+2].max():.2f} mm, ピーク(>0.02Hz) {f[m][a[m].argmax()]:.2f} Hz ({a[m].max():.2f} mm)")
    ax[1].axvline(0.2, color="r", ls="--", lw=.8)
    ax[0].set(xlabel="時間 [s]", ylabel="COP前後方向 [mm](平均除去)"); ax[0].legend(ncol=5, fontsize=9)
    ax[1].set(xlim=(0, 1), xlabel="周波数 [Hz]", ylabel="振幅 [mm]", title="COP前後方向のFFT(ハニング窓、赤破線=0.2 Hz)"); ax[1].legend(fontsize=9)
    for a_ in ax: a_.grid(alpha=.3)
    fig.suptitle("被験者1(mura)  0.2 Hz 正弦(20 cm/s, 15周期) 5試行", fontsize=14)
    fig.tight_layout(); fig.savefig(OUT / "mura_02hz_cop_fft.png", dpi=150)
