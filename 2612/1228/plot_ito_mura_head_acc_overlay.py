"""ito と 被験者1(mura) の頭部前後加速度(external_imu_count_2): 条件ごとに1回目/2回目を重ねた波形とFFT。
配置は ito_mura_cop_overlay.png と同じ(4行x4列)。
波形: 生波形(薄)に 10 Hz ローパス(4次バターワース, 零位相)を重ねる。FFTは生波形(平均除去)。
換算: (count - AccelZero) * AccelPrf * 9.80665 (metadata の device_parameters、AccelRange 該当レンジ)。重力補正なし。"""
import json
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
OUT = Path(__file__).parent
SAVED = Path(__file__).resolve().parents[2] / "research_sync/recordings/saved"
FS = 100.0
FC = 10.0                          # ローパス遮断周波数 [Hz]
C1, C2 = "#1f5fa8", "#e0301e"      # 1回目=青, 2回目=赤
CASES = [("VRなし", {"ito": [("111", "force_only"), ("113", "force_only")], "mura": [("001", "force_only"), ("008", "force_only")], "mura29": [("005", "force_only"), ("006", "force_only")], "takato": [("001", "force_only"), ("002", "force_only")]}),
         ("パススルー", {"ito": [("112", "force_only"), ("114", "force_only")], "mura": [("002", "force_only"), ("007", "force_only")], "mura29": [], "takato": [("003", "force_only"), ("004", "force_only")]}),
         ("head-locked", {"ito": [("109", "white_head_locked"), ("116", "white_head_locked")], "mura": [("003", "white_head_locked"), ("005", "white_head_locked")], "mura29": [("002", "dots_head_locked"), ("003", "dots_head_locked")], "takato": [("006", "dots_head_locked"), ("007", "dots_head_locked")]}),
         ("world-locked", {"ito": [("110", "white_world_locked"), ("115", "white_world_locked")], "mura": [("004", "white_world_locked"), ("006", "white_world_locked")], "mura29": [("001", "dots_world_locked"), ("004", "dots_world_locked")], "takato": [("005", "dots_world_locked"), ("008", "dots_world_locked")]})]
SUBJ = [("ito", "ito\n12/28 白壁"), ("mura", "被験者1(mura)\n12/28 白壁"), ("mura29", "被験者1(mura)\n12/29 点群壁"), ("takato", "takato\n12/29 点群壁")]
DATE = {"ito": "20261228", "mura": "20261228", "mura29": "20261229", "takato": "20261229"}
NAME = {"mura29": "mura"}
NAME_OVERRIDE = {("mura29", "001"): "tmura"}   # 12/29の最初の点群壁world-lockedは保存名がtmura(muraの打ち間違いと仮定)
SOS = butter(4, FC, fs=FS, output="sos")

def load(subj, num, kind):
    d = SAVED / f"{DATE[subj]}_{NAME_OVERRIDE.get((subj, num), NAME.get(subj, subj))}_100s_{kind}_{num}"
    c = pd.read_csv(next(d.glob("*combalance.csv")))
    p = json.loads(next(d.glob("*metadata.json")).read_text(encoding="utf-8-sig"))["device_parameters"]
    if kind == "force_only":
        s = pd.read_csv(next(d.glob("*100s.csv")))
        c = c[c.sample_index.isin(s.sample_index)]
    else:
        q = pd.read_csv(next(d.glob("*quest.csv")))
        t0, t1 = q.pc_mapped_time_s.iloc[0], q.pc_mapped_time_s.iloc[-1]
        c = c[(c.pc_estimated_sample_time_s >= t0) & (c.pc_estimated_sample_time_s <= t1)]
    c = c.iloc[:int(100 * FS)]   # 100秒以降は解析対象外
    ar = ["G2", "G4", "G8", "G16"].index(p["AccelRange"])
    scale = np.array(p["AccelPrf"]["values"]).reshape(2, 3, 4)[1, 2, ar]
    zero = np.array(p["AccelZero"]["values"]).reshape(2, 3, 4)[1, 2, ar]
    acc = (c.external_imu_count_2.to_numpy() - zero) * scale * 9.80665 * 1000   # mm/s^2
    acc = acc - acc.mean()
    return acc, sosfiltfilt(SOS, acc)

def spec(x):
    x = x - np.polyval(np.polyfit(np.arange(len(x)) / FS, x, 1), np.arange(len(x)) / FS)  # 線形トレンド除去(ドリフト・傾き)
    w = np.hanning(len(x))
    return np.fft.rfftfreq(len(x), 1 / FS), np.abs(np.fft.rfft(x * w)) * 2 / w.sum()

if __name__ == "__main__":
    fig, ax = plt.subplots(8, 4, figsize=(18, 26), sharex="row")
    for j, (cname, subs) in enumerate(CASES):
        for i, (s, slabel) in enumerate(SUBJ):
            if cname == "VRなし" and s in ("ito", "mura"):  # ito/muraは頭部IMUの装着忘れ(2612/1228)のためデータなし
                for r in (2*i, 2*i+1):
                    ax[r, j].text(.5, .5, "頭部IMU未装着", ha="center", va="center", transform=ax[r, j].transAxes, fontsize=14, color="gray")
                    ax[r, j].set_xlabel("時間 [s]" if r == 2*i else "周波数 [Hz]")
                continue
            if not subs[s]:   # この日は計測なし
                for r in (2*i, 2*i+1):
                    ax[r, j].text(.5, .5, "計測なし(12/29)", ha="center", va="center", transform=ax[r, j].transAxes, fontsize=14, color="gray")
                    ax[r, j].set_xlabel("時間 [s]" if r == 2*i else "周波数 [Hz]")
                continue
            for (num, kind), lab, col in zip(subs[s], ("1回目", "2回目"), (C1, C2)):
                raw, lp = load(s, num, kind)
                t = np.arange(len(raw)) / FS
                ax[2*i, j].plot(t, raw, color=col, lw=.5, alpha=.3)
                ax[2*i, j].plot(t, lp, color=col, lw=1.2, alpha=.95, label=f"{lab} ({num})")
                f, a = spec(raw); ax[2*i+1, j].plot(f, a, color=col, lw=1, alpha=.9, label=f"{lab} ({num})")
                k = np.argmax(a[(f >= 0.1)]) + np.searchsorted(f, 0.1)
                print(f"{slabel} {cname} {lab}({num}): n={len(raw)} RMS={raw.std():.1f} mm/s², LP{FC:g}Hz RMS={lp.std():.1f}, ピーク(>=0.1Hz) {f[k]:.2f} Hz ({a[k]:.2f} mm/s²)")
            ax[2*i+1, j].set_xlim(0, 5)
            ax[2*i, j].legend(fontsize=8, loc="upper right"); ax[2*i+1, j].legend(fontsize=8)
            ax[2*i, j].set_xlabel("時間 [s]"); ax[2*i+1, j].set_xlabel("周波数 [Hz]")
        ax[0, j].set_title(cname + ("(壁: 12/28=白壁, 12/29=点群壁)" if "locked" in cname else ""), fontsize=12)
    for i, (s, slabel) in enumerate(SUBJ):
        ax[2*i, 0].set_ylabel(f"{slabel}\n頭部前後加速度 [mm/s²]"); ax[2*i+1, 0].set_ylabel(f"{slabel}\nFFT振幅 [mm/s²]")
    for a in ax.flat: a.grid(alpha=.3)
    for i in range(4):  # FFTの縦軸は被験者内で共通(0.1 Hz未満のドリフトは除いて決める)
        top = max(np.max(l.get_ydata()[l.get_xdata() >= 0.1]) for a in ax[2*i+1] for l in a.get_lines())
        [a.set_ylim(0, top * 1.1) for a in ax[2*i+1]]
        lo, hi = zip(*[np.percentile(l.get_ydata(), [5, 95]) for a in ax[2*i] for l in a.get_lines()])
        m = 0.5 * (max(hi) - min(lo)); [a.set_ylim(min(lo) - m, max(hi) + m) for a in ax[2*i]]  # 末尾の急落は枠外
    fig.suptitle(f"頭部前後加速度 ito・被験者1(mura)・takato  1回目と2回目の重ね合わせ（波形: 生(薄)+{FC:g} Hz LP(濃)）", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.savefig(OUT / "ito_mura_head_acc_overlay.png", dpi=130)
