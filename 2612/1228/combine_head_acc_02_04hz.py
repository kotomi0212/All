"""ito_mura_head_acc_overlay.png の下に mura(被験者1) 0.2 Hz(試行1-5)・0.4 Hz(試行6-10)の頭部前後加速度の波形とFFTを並べて貼る。
波形: 生(薄)+10 Hz LP(濃)。FFTは刺激区間ぴったり(0.2 Hz: 0〜75 s, 0.4 Hz: 0〜37.5 s)の生波形(線形トレンド除去)。"""
import io, json
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from plot_ito_mura_head_acc_overlay import OUT, SAVED, FS, FC, SOS, spec

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]

def load(freq, n):
    d = SAVED / f"20261220_mura_pilot_ap_single_sine_20cm_s_{freq}hz_15cycles_{n:03d}"
    c = pd.read_csv(next(d.glob("*combalance.csv"))); q = pd.read_csv(next(d.glob("*quest.csv")))
    p = json.loads(next(d.glob("*metadata.json")).read_text(encoding="utf-8-sig"))["device_parameters"]
    t0, t1 = q.pc_mapped_time_s.iloc[0], q.pc_mapped_time_s.iloc[-1]
    c = c[(c.pc_estimated_sample_time_s >= t0) & (c.pc_estimated_sample_time_s <= t1)]
    ar = ["G2", "G4", "G8", "G16"].index(p["AccelRange"])
    scale = np.array(p["AccelPrf"]["values"]).reshape(2, 3, 4)[1, 2, ar]
    zero = np.array(p["AccelZero"]["values"]).reshape(2, 3, 4)[1, 2, ar]
    acc = (c.external_imu_count_2.to_numpy() - zero) * scale * 9.80665 * 1000   # mm/s^2
    return c.pc_estimated_sample_time_s.to_numpy() - t0, acc

if __name__ == "__main__":
    top = Image.open(OUT / "ito_mura_head_acc_overlay.png").convert("RGB")
    fig, ax = plt.subplots(2, 2, figsize=(18, 8.5))
    win = []   # 縦軸決定用: 刺激区間内の波形だけ
    for j, (freq, trials, tmax) in enumerate((("0.2", range(1, 6), 75), ("0.4", range(6, 11), 37.5))):
        for i, n in enumerate(trials):
            t, acc = load(freq, n); col = plt.cm.viridis(i / 4.5); lab = f"試行{i+1}"
            k = t <= tmax; x = acc[k] - acc[k].mean()
            raw = acc - acc[k].mean(); lp = sosfiltfilt(SOS, raw); win.append(lp[k])
            ax[0, j].plot(t, raw, color=col, lw=.4, alpha=.25); ax[0, j].plot(t, lp, color=col, lw=1, label=lab)
            f, a = spec(x); ax[1, j].plot(f, a, color=col, lw=1, label=lab)
            kk = np.argmin(abs(f - float(freq)))
            print(f"{freq}Hz 試行{i+1}({n}): {k.sum()/FS:.1f}s RMS={x.std():.1f} mm/s², 刺激周波数 振幅 {a[kk]:.2f} mm/s²")
        ax[0, j].axvline(tmax, color="k", ls=":", lw=1); ax[0, j].axvspan(tmax, t.max(), color="k", alpha=.05)
        ax[1, j].axvline(float(freq), color="r", ls="--", lw=.8)
        ax[0, j].set_title(f"被験者1(mura) {freq} Hz 正弦(20 cm/s, 15周期) 頭部前後加速度 (FFTは0〜{tmax} s, 点線以降は切り捨て)", fontsize=12)
        ax[0, j].set_xlabel("時間 [s]"); ax[0, j].legend(ncol=5, fontsize=9)
        ax[1, j].set(xlim=(0, 5), xlabel="周波数 [Hz]"); ax[1, j].legend(fontsize=9)
    lo, hi = zip(*[np.percentile(w, [0.5, 99.5]) for w in win])
    m = 0.15 * (max(hi) - min(lo)); [a.set_ylim(min(lo) - m, max(hi) + m) for a in ax[0]]
    top_ = max(np.max(np.asarray(l.get_ydata())[np.asarray(l.get_xdata()) >= 0.1]) for a in ax[1] for l in a.get_lines() if len(l.get_xdata()) > 2); [a.set_ylim(0, top_ * 1.1) for a in ax[1]]
    ax[0, 0].set_ylabel("頭部前後加速度 [mm/s²](平均除去)"); ax[1, 0].set_ylabel("FFT振幅 [mm/s²](ハニング窓, 赤破線=刺激周波数)")
    for a_ in ax.flat: a_.grid(alpha=.3)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, dpi=top.width / 18, format="png"); buf.seek(0)
    bot = Image.open(buf).convert("RGB")
    out = Image.new("RGB", (top.width, top.height + bot.height), "white")
    out.paste(top, (0, 0)); out.paste(bot, (0, top.height))
    out.save(OUT / "ito_mura_head_acc_overlay_with_02_04hz.png"); print(out.size)
