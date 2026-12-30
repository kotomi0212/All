"""視覚FBの寄与度の目安 = 1 - P_world / P_head(帯域パワー, Welch)。12/29 点群壁, 1回目÷1回目・2回目÷2回目。
P: Welch(25 s窓, 50%重なり, hann, 線形トレンド除去)の帯域平均パワー。mura 2回目(004)のIMUは段差前後連結版。"""
import sys
from pathlib import Path
import numpy as np
from scipy.signal import welch, butter, sosfiltfilt
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1228")); sys.path.insert(0, str(HERE))
import plot_ito_mura_cop_overlay as C
import plot_ito_mura_head_acc_overlay as A
from plot_head_vs_world_fft import stitch, SUBJ
STEPS = {("takato", "005"): [30.6, 51.7], ("takato", "008"): [14.2, 76.2], ("takato", "007"): [40.9]}   # 目視+窓平均差検出で決めたIMUの段差時刻[s]
def stitch_multi(x, steps, pre=.5, gap=3.0):
    """段差の0.5 s前〜3 s後を除き、各区間を直前区間の末尾5 s平均に水準合わせして連結"""
    cuts = [(int((t - pre) * FS), int((t + gap) * FS)) for t in sorted(steps)]
    segs, st = [], 0
    for a, b in cuts: segs.append(x[st:a]); st = b
    segs.append(x[st:]); out = [segs[0]]
    for sg in segs[1:]:
        out.append(sg - sg[:500].mean() + out[-1][-500:].mean())
    return np.concatenate(out)
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
USE_STEPS = "--raw" not in sys.argv
HP = float(sys.argv[sys.argv.index("--hp") + 1]) if "--hp" in sys.argv else None   # 超低周波トレンド除去: 零位相4次バターワースHP[Hz]
HPSOS = butter(4, HP, "highpass", fs=100.0, output="sos") if HP else None
SUF = ("" if USE_STEPS else "_rawimu") + (f"_hp{HP:g}" if HP else "")
FS = 100.0; BANDS = [(0.04, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5)]
def bandp(x):
    if HP: x = sosfiltfilt(HPSOS, x)
    f, p = welch(x, FS, window="hann", nperseg=2500, noverlap=1250, detrend="linear")
    return [p[(f >= a) & (f < b)].mean() for a, b in BANDS]
res = {}
for s in SUBJ:
    head, world = A.CASES[2][1][s], A.CASES[3][1][s]
    for r in range(2):
        for k in range(2):
            pw = []
            for num, kind in (head[k], world[k]):
                if r == 0: x = C.load(s, num, kind)
                else:
                    x, _ = A.load(s, num, kind)
                    if s == "mura29" and num == "004": x, _ = stitch(x)
                    elif (s, num) in STEPS and USE_STEPS: x = stitch_multi(x, STEPS[(s, num)])
                pw.append(np.array(bandp(x)))
            res[(s, r, k)] = (1 - pw[1] / pw[0], pw[0], pw[1])
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
labs = [f"{a:g}–{b:g} Hz" for a, b in BANDS]; xs = np.arange(len(BANDS))
for j, (s, (lab, col)) in enumerate(SUBJ.items()):
    for r, nm in enumerate(("COP前後方向", "頭部前後加速度")):
        a = ax[r, j]
        for k in range(2):
            c, ph, pwd = res[(s, r, k)]
            a.bar(xs + (k - .5) * .38, c * 100, .36, color=col, alpha=1 if k == 0 else .5, label=f"{k+1}回目")
            print(lab, nm, f"{k+1}回目", "寄与度[%]", np.round(c * 100, 0), "P_head", np.round(ph, 3), "P_world", np.round(pwd, 3))
        a.axhline(0, color="k", lw=.8); a.set_xticks(xs); a.set_xticklabels(labs); a.grid(axis="y", alpha=.3); a.legend(fontsize=8)
        a.set_title(f"{lab}  {nm}", fontsize=11)
        if j == 0: a.set_ylabel("視覚FB寄与度 [%]\n= (1 − P空間固定/P頭部固定)×100")
fig.suptitle("12/29 点群壁: 周波数帯ごとの視覚FB寄与度の目安 (正=空間固定で動揺が小さい)" + ("" if USE_STEPS else " ※IMU段差補正なし") + (f"\n超低周波除去: {HP:g} Hz ハイパス(零位相4次)後" if HP else ""), fontsize=12)
fig.tight_layout(rect=(0, 0, 1, .97))
fig.savefig(HERE / f"vision_contribution_bands{SUF}.png", dpi=130); fig.savefig(HERE / f"vision_contribution_bands{SUF}.svg", format="svg")
