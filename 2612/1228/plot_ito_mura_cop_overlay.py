"""ito と 被験者1(mura) のCOP前後方向: 条件ごとに1回目/2回目を重ねた波形とFFT。
mura順序: VRなし(001)→パススルー(002)→4試行(003-006)→パススルー(007)→VRなし(008)"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
OUT = Path(__file__).parent
SAVED = Path(__file__).resolve().parents[2] / "research_sync/recordings/saved"
FS = 100.0
C1, C2 = "#1f5fa8", "#e0301e"  # 1回目=青, 2回目=赤
# 条件: (名前, {被験者: [(番号, フォルダ種別), ...] 1回目,2回目})
CASES = [("VRなし", {"ito": [("111", "force_only"), ("113", "force_only")], "mura": [("001", "force_only"), ("008", "force_only")], "mura29": [("005", "force_only"), ("006", "force_only")], "takato": [("001", "force_only"), ("002", "force_only")]}),
         ("パススルー", {"ito": [("112", "force_only"), ("114", "force_only")], "mura": [("002", "force_only"), ("007", "force_only")], "mura29": [], "takato": [("003", "force_only"), ("004", "force_only")]}),
         ("head-locked", {"ito": [("109", "white_head_locked"), ("116", "white_head_locked")], "mura": [("003", "white_head_locked"), ("005", "white_head_locked")], "mura29": [("002", "dots_head_locked"), ("003", "dots_head_locked")], "takato": [("006", "dots_head_locked"), ("007", "dots_head_locked")]}),
         ("world-locked", {"ito": [("110", "white_world_locked"), ("115", "white_world_locked")], "mura": [("004", "white_world_locked"), ("006", "white_world_locked")], "mura29": [("001", "dots_world_locked"), ("004", "dots_world_locked")], "takato": [("005", "dots_world_locked"), ("008", "dots_world_locked")]})]
SUBJ = [("ito", "ito\n12/28 白壁"), ("mura", "被験者1(mura)\n12/28 白壁"), ("mura29", "被験者1(mura)\n12/29 点群壁"), ("takato", "takato\n12/29 点群壁")]
DATE = {"ito": "20261228", "mura": "20261228", "mura29": "20261229", "takato": "20261229"}
NAME = {"mura29": "mura"}
NAME_OVERRIDE = {("mura29", "001"): "tmura"}   # 12/29の最初の点群壁world-lockedは保存名がtmura(muraの打ち間違いと仮定)

def load(subj, num, kind):
    d = SAVED / f"{DATE[subj]}_{NAME_OVERRIDE.get((subj, num), NAME.get(subj, subj))}_100s_{kind}_{num}"
    c = pd.read_csv(next(d.glob("*combalance.csv")))
    if kind == "force_only":
        s = pd.read_csv(next(d.glob("*100s.csv")))
        c = c[c.sample_index.isin(s.sample_index)]
    else:
        q = pd.read_csv(next(d.glob("*quest.csv")))
        t0, t1 = q.pc_mapped_time_s.iloc[0], q.pc_mapped_time_s.iloc[-1]
        c = c[(c.pc_estimated_sample_time_s >= t0) & (c.pc_estimated_sample_time_s <= t1)]
    c = c.iloc[:int(100 * FS)]   # 100秒以降は解析対象外
    cop = -c.sensor_Mx_Nm.to_numpy() / c.sensor_Fz_N.to_numpy() * 1000
    return cop - cop.mean()

def spec(x):
    w = np.hanning(len(x))
    return np.fft.rfftfreq(len(x), 1/FS), np.abs(np.fft.rfft(x * w)) * 2 / w.sum()

if __name__ == "__main__":
    fig, ax = plt.subplots(8, 4, figsize=(18, 26), sharex="row")
    for j, (cname, subs) in enumerate(CASES):
        for i, (s, slabel) in enumerate(SUBJ):
            if not subs[s]:   # この日は計測なし
                for r in (2*i, 2*i+1):
                    ax[r, j].text(.5, .5, "計測なし(12/29)", ha="center", va="center", transform=ax[r, j].transAxes, fontsize=14, color="gray")
                    ax[r, j].set_xlabel("時間 [s]" if r == 2*i else "周波数 [Hz]")
                continue
            for k, ((num, kind), lab, col) in enumerate(zip(subs[s], ("1回目", "2回目"), (C1, C2))):
                x = load(s, num, kind)
                ax[2*i, j].plot(np.arange(len(x)) / FS, x, color=col, lw=1, alpha=.9, label=f"{lab} ({num})")
                f, a = spec(x); ax[2*i+1, j].plot(f, a, color=col, lw=1, alpha=.9, label=f"{lab} ({num})")
                kk = np.argmax(a[1:]) + 1
                print(f"{slabel} {cname} {lab}({num}): n={len(x)} SD={x.std():.2f} mm, ピーク {f[kk]:.2f} Hz ({a[kk]:.2f} mm)")
            ax[2*i, j].set_ylim(*((-50, 50) if s == "takato" else (-20, 20))); ax[2*i+1, j].set_xlim(0, 1)
            ax[2*i, j].legend(fontsize=8, loc="upper right"); ax[2*i+1, j].legend(fontsize=8)
            ax[2*i, j].set_xlabel("時間 [s]"); ax[2*i+1, j].set_xlabel("周波数 [Hz]")
        ax[0, j].set_title(cname + ("(壁: 12/28=白壁, 12/29=点群壁)" if "locked" in cname else ""), fontsize=12)
    for i, (s, slabel) in enumerate(SUBJ):
        ax[2*i, 0].set_ylabel(f"{slabel}\nCOP前後方向 [mm]"); ax[2*i+1, 0].set_ylabel(f"{slabel}\nFFT振幅 [mm]")
    for a in ax.flat: a.grid(alpha=.3)
    for i in range(4):  # FFTの縦軸は被験者内で共通
        top = max(a.get_ylim()[1] for a in ax[2*i+1]); [a.set_ylim(0, top) for a in ax[2*i+1]]
    fig.suptitle("COP前後方向 ito・被験者1(mura)・takato  1回目と2回目の重ね合わせ", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.savefig(OUT / "ito_mura_cop_overlay.png", dpi=130)
