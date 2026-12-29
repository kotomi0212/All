"""12/29(点群壁)の head-locked と world-locked の FFT を比較(COP前後方向・頭部前後加速度, 0-0.5 Hz)。
mura 12/29 world-locked 004 は約61 sでIMU位置がずれたため、段差の前後をレベル合わせして連結(段差直後3 sは過渡として除外)。
注: 12/29の点群壁は動く刺激なし(amplitude_multiple=0)。"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1228"))
import plot_ito_mura_cop_overlay as C
import plot_ito_mura_head_acc_overlay as A
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
FS = 100.0; FMAX = 0.5; GAP = 3.0
def stitch(x):
    """最大の平均段差位置を検出し、前後を連結(後半を前半末尾5sの平均にレベル合わせ)"""
    w = 200; d = np.array([x[i:i+w].mean() - x[i-w:i].mean() for i in range(w, len(x) - w)])
    i = int(np.argmax(np.abs(d))) + w
    a = x[:i - 50]; b = x[i + int(GAP * FS):]
    b = b - b[:500].mean() + a[-500:].mean()
    return np.concatenate([a, b]), i / FS
def spec(x):
    t = np.arange(len(x)) / FS; x = x - np.polyval(np.polyfit(t, x, 1), t); w = np.hanning(len(x))
    return np.fft.rfftfreq(len(x), 1 / FS), np.abs(np.fft.rfft(x * w)) * 2 / w.sum()
SUBJ = {"mura29": ("被験者1(mura)", "#1f5fa8"), "takato": ("takato", "#e0701e")}
COND = [("head-locked(頭部固定)", 2), ("world-locked(空間固定)", 3)]
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
for j, (cname, ci) in enumerate(COND):
    for s, (lab, col) in SUBJ.items():
        for k, (num, kind) in enumerate(A.CASES[ci][1][s]):
            ls = "-" if k == 0 else "--"; tag = f"{lab} {k+1}回目"
            x = C.load(s, num, kind); f, sp = spec(x); ax[0, j].plot(f, sp, color=col, ls=ls, lw=1.2, label=tag)
            raw, _ = A.load(s, num, kind)
            if s == "mura29" and num == "004": raw, ts = stitch(raw); tag += "(IMU段差を前後連結)"; print(tag, len(raw))
            f, sp = spec(raw); ax[1, j].plot(f, sp, color=col, ls=ls, lw=1.2, label=tag)
    ax[0, j].set_title(cname + "(点群壁)", fontsize=12)
for r, yl in enumerate(("COP前後方向 FFT振幅 [mm]", "頭部前後加速度 FFT振幅 [mm/s²]")):
    top = max(l.get_ydata()[l.get_xdata() <= FMAX].max() for a in ax[r] for l in a.get_lines() if len(l.get_xdata()) > 2)
    for a in ax[r]:
        a.set_xlim(0, FMAX); a.set_ylim(0, top * 1.1); a.set_xlabel("周波数 [Hz]"); a.set_ylabel(yl); a.grid(alpha=.3); a.legend(fontsize=8)
fig.suptitle("12/29 点群壁: 頭部固定 vs 空間固定 FFT (0〜0.5 Hz)", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(HERE / "head_vs_world_fft.png", dpi=130); fig.savefig(HERE / "head_vs_world_fft.svg", format="svg")
