"""被験者ごと(ito / mura / takato)に、COP前後方向と頭部前後加速度を試行を重ねずにまとめたSVGを出力(計6枚)。
各被験者の日ごとのブロック: 1回目波形・2回目波形・1回目FFT・2回目FFT の4段 x 条件4列。
muraのみ、下に 0.2/0.4 Hz 正弦(試行1-5)を1試行1段で追加。
出力: ito_cop.svg, ito_imu.svg, mura_cop.svg, mura_imu.svg, takato_cop.svg, takato_imu.svg"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import sosfiltfilt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1228"))
import plot_ito_mura_cop_overlay as C
import plot_ito_mura_head_acc_overlay as A
import combine_ito_mura_02hz as CC
import combine_head_acc_02_04hz as AA

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
FS = 100.0
COLS = (C.C1, C.C2)
WALL = "(壁: 12/28=白壁, 12/29=点群壁)"
GROUPS = {"ito": ["ito"], "mura": ["mura", "mura29"], "takato": ["takato"]}
TITLE = {"ito": "ito", "mura": "被験者1(mura)", "takato": "takato"}

def fill_subject(ax, mod, s, slabel, acc, first):
    """ax: 4行x4列。1回目波形/2回目波形/1回目FFT/2回目FFT"""
    wave_vals, fft_tops = [], []
    for j, (cname, subs) in enumerate(mod.CASES):
        if first: ax[0, j].set_title(cname + (WALL if "locked" in cname else ""), fontsize=11)
        trials = subs[s]
        no_imu = acc and cname == "VRなし" and s in ("ito", "mura")
        for k in range(2):
            for r in (k, 2 + k):
                a = ax[r, j]
                if not trials or no_imu or k >= len(trials):
                    msg = "頭部IMU未装着" if no_imu else ("計測なし(12/29)" if not trials else "")
                    if msg: a.text(.5, .5, msg, ha="center", va="center", transform=a.transAxes, fontsize=12, color="gray")
                    continue
                num, kind = trials[k]
                if acc:
                    raw, lp = mod.load(s, num, kind); t = np.arange(len(raw)) / FS
                    if r < 2: a.plot(t, raw, color=COLS[k], lw=.5, alpha=.3); a.plot(t, lp, color=COLS[k], lw=1.2); wave_vals.append(lp)
                    else: f, sp = mod.spec(raw); a.plot(f, sp, color=COLS[k], lw=1); a.set_xlim(0, .5); fft_tops.append(sp[(f >= .1) & (f <= .5)].max())
                else:
                    x = mod.load(s, num, kind); t = np.arange(len(x)) / FS
                    if r < 2: a.plot(t, x, color=COLS[k], lw=1)
                    else: f, sp = mod.spec(x); a.plot(f, sp, color=COLS[k], lw=1); a.set_xlim(0, .5); fft_tops.append(sp[f <= .5].max())
                a.text(.99, .94, f"{k+1}回目 ({num})", transform=a.transAxes, ha="right", va="top", fontsize=8, color=COLS[k])
    return wave_vals, fft_tops

def finish_subject(ax, s, slabel, acc, wave_vals, fft_tops):
    for j in range(4):
        if acc and wave_vals:
            lo, hi = zip(*[np.percentile(w, [5, 95]) for w in wave_vals]); m = .5 * (max(hi) - min(lo))
            for r in (0, 1): ax[r, j].set_ylim(min(lo) - m, max(hi) + m)
        elif not acc:
            for r in (0, 1): ax[r, j].set_ylim(*((-50, 50) if s == "takato" else (-20, 20)))
        if fft_tops:
            for r in (2, 3): ax[r, j].set_ylim(0, max(fft_tops) * 1.1)
        for r in (0, 1): ax[r, j].set_xlabel("時間 [s]", fontsize=8)
        for r in (2, 3): ax[r, j].set_xlabel("周波数 [Hz]", fontsize=8)
    yl = "頭部前後加速度 [mm/s²]" if acc else "COP前後方向 [mm]"; fy = "FFT振幅 [mm/s²]" if acc else "FFT振幅 [mm]"
    for k in range(2):
        ax[k, 0].set_ylabel(f"{slabel}\n{k+1}回目 {yl}", fontsize=9); ax[2 + k, 0].set_ylabel(f"{slabel}\n{k+1}回目 {fy}", fontsize=9)

def fill_freq(ax, acc):
    win = []
    for j, (freq, trials, tmax) in enumerate((("0.2", range(1, 6), 75), ("0.4", range(6, 11), 37.5))):
        for i, n in enumerate(trials):
            aw, af = ax[i, 2 * j], ax[i, 2 * j + 1]
            if acc:
                t, a_ = AA.load(freq, n); k = t <= tmax; raw = a_ - a_[k].mean(); lp = sosfiltfilt(A.SOS, raw); win.append(lp[k])
                aw.plot(t, raw, color="0.3", lw=.4, alpha=.3); aw.plot(t, lp, color="0.2", lw=1)
                f, sp = A.spec(raw[k]); af.plot(f, sp, color="0.2", lw=1); af.set_xlim(0, .5)
            else:
                t, cf, ts, vs = CC.load_full(freq, n); aw.plot(t, cf - cf[:int(tmax * FS)].mean(), color="0.2", lw=1)
                x = CC.load(freq, n, tmax); w = np.hanning(len(x)); f = np.fft.rfftfreq(len(x), 1 / FS); sp = np.abs(np.fft.rfft(x * w)) * 2 / w.sum()
                af.plot(f, sp, color="0.2", lw=1); af.set_xlim(0, .5); aw.set_ylim(-70, 45); aw.plot(ts, vs * 100, color="0.5", alpha=.5, lw=1.2)
            aw.axvline(tmax, color="k", ls=":", lw=1); aw.axvspan(tmax, t.max(), color="k", alpha=.05); af.axvline(float(freq), color="r", ls="--", lw=.8)
            aw.text(.01, .94, f"試行{i+1}", transform=aw.transAxes, va="top", fontsize=8); af.text(.99, .94, f"試行{i+1}", transform=af.transAxes, ha="right", va="top", fontsize=8)
            aw.set_xlabel("時間 [s]", fontsize=8); af.set_xlabel("周波数 [Hz]", fontsize=8)
        ax[0, 2 * j].set_title(f"mura {freq} Hz 正弦 波形(点線以降はFFT対象外" + ("" if acc else ", 灰線=刺激速度目安") + ")", fontsize=10)
        ax[0, 2 * j + 1].set_title(f"FFT(0〜{tmax} s, 赤破線={freq} Hz)", fontsize=10)
    if acc:
        lo, hi = zip(*[np.percentile(w, [.5, 99.5]) for w in win]); m = .15 * (max(hi) - min(lo))
        for r in range(5):
            for c in (0, 2): ax[r, c].set_ylim(min(lo) - m, max(hi) + m)
        top = max(np.max(np.asarray(l.get_ydata())[(np.asarray(l.get_xdata()) >= .1) & (np.asarray(l.get_xdata()) <= .5)]) for r in range(5) for c in (1, 3) for l in ax[r, c].get_lines() if len(l.get_xdata()) > 2)
        for r in range(5):
            for c in (1, 3): ax[r, c].set_ylim(0, top * 1.1)
    else:
        for c in (1, 3):
            top = max(l.get_ydata()[l.get_xdata() <= .5].max() for r in range(5) for l in ax[r, c].get_lines() if len(l.get_xdata()) > 2)
            for r in range(5): ax[r, c].set_ylim(0, top * 1.1)
    for r in range(5):
        ax[r, 0].set_ylabel("頭部前後加速度 [mm/s²]" if acc else "COP前後方向 [mm]", fontsize=9); ax[r, 1].set_ylabel("FFT振幅", fontsize=9)

def build(group, acc):
    mod = A if acc else C
    keys = GROUPS[group]; nrow = 4 * len(keys) + (5 if group == "mura" else 0)
    fig, ax = plt.subplots(nrow, 4, figsize=(18, 2.35 * nrow + 1.0), squeeze=False)
    for i, s in enumerate(keys):
        slabel = dict(mod.SUBJ)[s]
        wv, ft = fill_subject(ax[4 * i:4 * i + 4], mod, s, slabel, acc, first=(i == 0))
        finish_subject(ax[4 * i:4 * i + 4], s, slabel, acc, wv, ft)
    if group == "mura": fill_freq(ax[4 * len(keys):], acc)
    for a in ax.flat: a.grid(alpha=.3); a.tick_params(labelsize=8)
    name = "頭部前後加速度(波形: 生(薄)+10 Hz LP(濃))" if acc else "COP前後方向"
    fig.suptitle(f"{TITLE[group]}  {name}  試行別(重ねずに1試行ずつ)", fontsize=15, y=0.998)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    return fig

if __name__ == "__main__":
    for g in ("ito", "mura", "takato"):
        for acc, suf in ((False, "cop"), (True, "imu")):
            fig = build(g, acc); out = HERE / f"{g}_{suf}.svg"; fig.savefig(out, format="svg"); plt.close(fig); print(out.name, out.stat().st_size // 1024, "KB")
