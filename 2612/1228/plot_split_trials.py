"""試行を重ねずに1試行ずつ別パネルで表示する版(COP前後方向 / 頭部前後加速度)。
被験者ごとに 1回目波形・2回目波形・1回目FFT・2回目FFT の4段。下にmura 0.2/0.4 Hz 試行1-5を1試行1段で並べる。
出力: ito_mura_cop_split.png, ito_mura_head_acc_split.png"""
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import sosfiltfilt
from PIL import Image
import plot_ito_mura_cop_overlay as C
import plot_ito_mura_head_acc_overlay as A
import combine_ito_mura_02hz as CC
import combine_head_acc_02_04hz as AA

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
OUT, FS = C.OUT, C.FS
COLS = (C.C1, C.C2)
WALL = "(壁: 12/28=白壁, 12/29=点群壁)"

def blocks(mode):
    acc = mode == "acc"
    mod = A if acc else C
    nS = len(mod.SUBJ)
    fig, ax = plt.subplots(4 * nS, 4, figsize=(18, 2.35 * 4 * nS), squeeze=False)
    for i, (s, slabel) in enumerate(mod.SUBJ):
        b = 4 * i
        wave_vals, fft_tops = [], []
        for j, (cname, subs) in enumerate(mod.CASES):
            ax[0, j].set_title(cname + (WALL if "locked" in cname else ""), fontsize=11) if i == 0 else None
            trials = subs[s]
            no_imu = acc and cname == "VRなし" and s in ("ito", "mura")
            for k in range(2):
                for r in (b + k, b + 2 + k):
                    a = ax[r, j]
                    if not trials or no_imu or k >= len(trials):
                        msg = "頭部IMU未装着" if no_imu else ("計測なし(12/29)" if not trials else "")
                        if msg: a.text(.5, .5, msg, ha="center", va="center", transform=a.transAxes, fontsize=12, color="gray")
                        continue
                    num, kind = trials[k]
                    if acc:
                        raw, lp = mod.load(s, num, kind); t = np.arange(len(raw)) / FS
                        if r < b + 2:
                            a.plot(t, raw, color=COLS[k], lw=.5, alpha=.3); a.plot(t, lp, color=COLS[k], lw=1.2); wave_vals.append(lp)
                        else:
                            f, sp = mod.spec(raw); a.plot(f, sp, color=COLS[k], lw=1); a.set_xlim(0, 5)
                            fft_tops.append(sp[f >= 0.1].max())
                    else:
                        x = mod.load(s, num, kind); t = np.arange(len(x)) / FS
                        if r < b + 2: a.plot(t, x, color=COLS[k], lw=1)
                        else:
                            f, sp = mod.spec(x); a.plot(f, sp, color=COLS[k], lw=1); a.set_xlim(0, 1); fft_tops.append(sp.max())
                    a.text(.99, .94, f"{k+1}回目 ({num})", transform=a.transAxes, ha="right", va="top", fontsize=8, color=COLS[k])
        # 被験者内で縦軸共通
        for j in range(4):
            if acc and wave_vals:
                lo, hi = zip(*[np.percentile(w, [5, 95]) for w in wave_vals]); m = .5 * (max(hi) - min(lo))
                for r in (b, b + 1): ax[r, j].set_ylim(min(lo) - m, max(hi) + m)
            elif not acc:
                for r in (b, b + 1): ax[r, j].set_ylim(*((-50, 50) if s == "takato" else (-20, 20)))
            if fft_tops:
                for r in (b + 2, b + 3): ax[r, j].set_ylim(0, max(fft_tops) * 1.1)
        yl = "頭部前後加速度 [mm/s²]" if acc else "COP前後方向 [mm]"
        fy = "FFT振幅 [mm/s²]" if acc else "FFT振幅 [mm]"
        for k in range(2):
            ax[b + k, 0].set_ylabel(f"{slabel}\n{k+1}回目 {yl}", fontsize=9)
            ax[b + 2 + k, 0].set_ylabel(f"{slabel}\n{k+1}回目 {fy}", fontsize=9)
        for j in range(4):
            for r in (b, b + 1): ax[r, j].set_xlabel("時間 [s]", fontsize=8)
            for r in (b + 2, b + 3): ax[r, j].set_xlabel("周波数 [Hz]", fontsize=8)
    for a in ax.flat: a.grid(alpha=.3); a.tick_params(labelsize=8)
    name = "頭部前後加速度(波形: 生(薄)+10 Hz LP(濃))" if acc else "COP前後方向"
    fig.suptitle(f"{name} ito・被験者1(mura)・takato  試行別(重ねずに1試行ずつ)", fontsize=15, y=0.997)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    buf = io.BytesIO(); fig.savefig(buf, dpi=130, format="png"); buf.seek(0)
    return Image.open(buf).convert("RGB")

def freq_section(mode):
    acc = mode == "acc"
    fig, ax = plt.subplots(5, 4, figsize=(18, 11.5), squeeze=False)
    win = []
    for j, (freq, trials, tmax) in enumerate((("0.2", range(1, 6), 75), ("0.4", range(6, 11), 37.5))):
        for i, n in enumerate(trials):
            aw, af = ax[i, 2*j], ax[i, 2*j + 1]
            if acc:
                t, a_ = AA.load(freq, n); k = t <= tmax
                raw = a_ - a_[k].mean(); lp = sosfiltfilt(A.SOS, raw); win.append(lp[k])
                aw.plot(t, raw, color="0.3", lw=.4, alpha=.3); aw.plot(t, lp, color="0.2", lw=1)
                f, sp = A.spec(raw[k]); af.plot(f, sp, color="0.2", lw=1); af.set_xlim(0, 5)
            else:
                t, cf, ts, vs = CC.load_full(freq, n)
                aw.plot(t, cf - cf[:int(tmax * FS)].mean(), color="0.2", lw=1)
                x = CC.load(freq, n, tmax); w = np.hanning(len(x))
                f = np.fft.rfftfreq(len(x), 1 / FS); sp = np.abs(np.fft.rfft(x * w)) * 2 / w.sum()
                af.plot(f, sp, color="0.2", lw=1); af.set_xlim(0, 1)
                aw.set_ylim(-70, 45)
                aw.plot(ts, vs * 100, color="0.5", alpha=.5, lw=1.2)   # 刺激速度(±20 cm/s, 目安: 1 cm/s=1 mm相当)
            aw.axvline(tmax, color="k", ls=":", lw=1); aw.axvspan(tmax, t.max(), color="k", alpha=.05)
            af.axvline(float(freq), color="r", ls="--", lw=.8)
            aw.text(.01, .94, f"試行{i+1}", transform=aw.transAxes, va="top", fontsize=8); af.text(.99, .94, f"試行{i+1}", transform=af.transAxes, ha="right", va="top", fontsize=8)
            aw.set_xlabel("時間 [s]", fontsize=8); af.set_xlabel("周波数 [Hz]", fontsize=8)
        ax[0, 2*j].set_title(f"被験者1(mura) {freq} Hz 正弦 波形(点線以降はFFT対象外" + ("" if acc else ", 灰線=刺激速度目安") + ")", fontsize=10)
        ax[0, 2*j + 1].set_title(f"FFT(0〜{tmax} s, 赤破線={freq} Hz)", fontsize=10)
    if acc:
        lo, hi = zip(*[np.percentile(w, [.5, 99.5]) for w in win]); m = .15 * (max(hi) - min(lo))
        for r in range(5):
            for c in (0, 2): ax[r, c].set_ylim(min(lo) - m, max(hi) + m)
        top = max(np.max(np.asarray(l.get_ydata())[np.asarray(l.get_xdata()) >= .1]) for r in range(5) for c in (1, 3) for l in ax[r, c].get_lines() if len(l.get_xdata()) > 2)
        for r in range(5):
            for c in (1, 3): ax[r, c].set_ylim(0, top * 1.1)
    else:
        for c in (1, 3):
            top = max(l.get_ydata().max() for r in range(5) for l in ax[r, c].get_lines() if len(l.get_xdata()) > 2)
            for r in range(5): ax[r, c].set_ylim(0, top * 1.1)
    for r in range(5):
        ax[r, 0].set_ylabel("頭部前後加速度 [mm/s²]" if acc else "COP前後方向 [mm]", fontsize=9)
        ax[r, 1].set_ylabel("FFT振幅", fontsize=9)
    for a in ax.flat: a.grid(alpha=.3); a.tick_params(labelsize=8)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, dpi=130, format="png"); buf.seek(0)
    return Image.open(buf).convert("RGB")

if __name__ == "__main__":
    for mode, fn in (("cop", "ito_mura_cop_split.png"), ("acc", "ito_mura_head_acc_split.png")):
        top, bot = blocks(mode), freq_section(mode)
        out = Image.new("RGB", (max(top.width, bot.width), top.height + bot.height), "white")
        out.paste(top, (0, 0)); out.paste(bot, (0, top.height)); out.save(OUT / fn); print(fn, out.size)
