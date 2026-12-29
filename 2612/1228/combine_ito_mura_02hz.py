"""ito_mura_cop_overlay.png の下に mura 0.2 Hz(試行1-5)・0.4 Hz(試行6-10)の波形とFFTを並べて貼る。
FFTは刺激区間ぴったり(0.2 Hz: 0〜75 s, 0.4 Hz: 0〜37.5 s)"""
import io
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from plot_mura_02hz_fft import OUT, SAVED, FS

def load_full(freq, n):
    """切り捨て前の全区間: (時間[s], COP[mm]平均除去(tmax内の平均), 刺激時間, 刺激速度[m/s])"""
    d = SAVED / f"20261220_mura_pilot_ap_single_sine_20cm_s_{freq}hz_15cycles_{n:03d}"
    c = pd.read_csv(next(d.glob("*combalance.csv"))); q = pd.read_csv(next(d.glob("*quest.csv")))
    t0, t1 = q.pc_mapped_time_s.iloc[0], q.pc_mapped_time_s.iloc[-1]
    c = c[(c.pc_estimated_sample_time_s >= t0) & (c.pc_estimated_sample_time_s <= t1)]
    cop = -c.sensor_Mx_Nm.to_numpy() / c.sensor_Fz_N.to_numpy() * 1000
    return (c.pc_estimated_sample_time_s.to_numpy() - t0, cop, q.pc_mapped_time_s.to_numpy() - t0, q.ap_velocity_m_s.to_numpy())

def load(freq, n, tmax=None):
    d = SAVED / f"20261220_mura_pilot_ap_single_sine_20cm_s_{freq}hz_15cycles_{n:03d}"
    c = pd.read_csv(next(d.glob("*combalance.csv"))); q = pd.read_csv(next(d.glob("*quest.csv")))
    t0, t1 = q.pc_mapped_time_s.iloc[0], q.pc_mapped_time_s.iloc[-1]
    c = c[(c.pc_estimated_sample_time_s >= t0) & (c.pc_estimated_sample_time_s <= t1)]
    cop = -c.sensor_Mx_Nm.to_numpy() / c.sensor_Fz_N.to_numpy() * 1000
    if tmax: cop = cop[:int(tmax * FS)]
    return cop - cop.mean()

if __name__ == "__main__":
    top = Image.open(OUT / "ito_mura_cop_overlay.png").convert("RGB")
    fig, ax = plt.subplots(2, 2, figsize=(18, 8.5), sharey="row")
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
    for j, (freq, trials, tmax) in enumerate((("0.2", range(1, 6), 75), ("0.4", range(6, 11), 37.5))):
        for i, n in enumerate(trials):
            x = load(freq, n, tmax); col = plt.cm.viridis(i / 4.5)
            w = np.hanning(len(x)); f = np.fft.rfftfreq(len(x), 1/FS); a = np.abs(np.fft.rfft(x * w)) * 2 / w.sum()
            lab = f"試行{i+1}"
            tt, cf, _, _ = load_full(freq, n)
            ax[0, j].plot(tt, cf - cf[:int(tmax * FS)].mean(), color=col, lw=.9, label=lab); ax[1, j].plot(f, a, color=col, lw=1, label=lab)
            k = np.argmin(abs(f - float(freq))); print(f"{freq}Hz 試行{i+1}({n}): {len(x)/FS:.1f}s SD={x.std():.2f} mm, 刺激周波数 振幅 {a[k]:.2f} mm")
        _, _, ts, vs = load_full(freq, range(1, 6)[0] if freq == "0.2" else 6)
        ax2 = ax[0, j].twinx(); pass
        ax2.plot(ts, vs * 100, color="0.5", alpha=.5, lw=1.2); ax2.set_ylim(-70, 45); ax[0, j].set_ylim(-70, 45); ax2.set_yticks([])   # 刺激は0中心(目安, 左軸と同スケール: 1 cm/s=1 mm相当)
        ax[0, j].text(0.01, 0.03, "灰: 刺激速度(±20 cm/s, 目安)", transform=ax[0, j].transAxes, color="0.45", fontsize=9); ax[0, j].set_zorder(ax2.get_zorder() + 1); ax[0, j].patch.set_visible(False)
        ax[0, j].axvline(tmax, color="k", ls=":", lw=1); ax[0, j].axvspan(tmax, ts.max(), color="k", alpha=.05)
        ax[1, j].axvline(float(freq), color="r", ls="--", lw=.8)
        ax[0, j].set_title(f"被験者1(mura) {freq} Hz 正弦(20 cm/s, 15周期) (FFTは0〜{tmax} s, 点線以降は切り捨て)", fontsize=12)
        ax[0, j].set_xlabel("時間 [s]"); ax[0, j].legend(ncol=5, fontsize=9)
        ax[1, j].set(xlim=(0, 1), xlabel="周波数 [Hz]"); ax[1, j].legend(fontsize=9)
    ax[0, 0].set_ylabel("COP前後方向 [mm](平均除去)"); ax[1, 0].set_ylabel("FFT振幅 [mm](ハニング窓, 赤破線=刺激周波数)")
    for a_ in ax.flat: a_.grid(alpha=.3)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, dpi=top.width / 18, format="png"); buf.seek(0)
    bot = Image.open(buf).convert("RGB")
    out = Image.new("RGB", (top.width, top.height + bot.height), "white")
    out.paste(top, (0, 0)); out.paste(bot, (0, top.height))
    out.save(OUT / "ito_mura_cop_overlay_with_02hz.png"); print(out.size)
