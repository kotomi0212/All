"""seguchi(実験者)を除く静止立位(100 s)のCOP(AP) FFT振幅(0〜1 Hz). 個別パネルと重ね合わせの2枚."""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
src = (HERE / "quiet_stance_cop_lowpass_fft.py").read_text(encoding="utf-8").split("sos = butter")[0]
ns = {"__file__": str(HERE / "quiet_stance_cop_lowpass_fft.py")}
exec(compile(src, "cop", "exec"), ns)
SUBJ = [("mura", "被験者1"), ("kishi", "kishi"), ("onishi", "onishi"), ("iwamoto", "iwamoto"),
        ("kamiya", "kamiya"), ("otsubo", "otsubo"), ("takato", "takato")]
spec = {}
for name, label in SUBJ:
    folder, = ns["SAVED"].glob(f"*_{name}_100s_rest_*")
    t, x = ns["load_raw_cop"](folder)
    x = x - x.mean()
    w = np.hanning(len(x))
    spec[label] = (np.fft.rfftfreq(len(x), ns["DT"]), np.abs(np.fft.rfft(x * w)) * 2 / w.sum())

plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
ORANGE = "#bc641c"
for same, suffix, note in ((True, "", "縦軸共通"), (False, "_free", "縦軸は各自")):
    fig, axes = plt.subplots(4, 2, figsize=(11, 12), sharex=True, sharey=same, layout="constrained")
    for ax, (label, (f, a)) in zip(axes.flat, spec.items()):
        ax.plot(f, a, lw=1.1, color=ORANGE)
        ax.set_title(label, fontsize=10); ax.grid(alpha=.3); ax.set_xlim(0, 1)
        ax.set_ylabel("振幅ゲイン [mm]")
        ax.set_xlabel("周波数 [Hz]")
        ax.xaxis.set_tick_params(labelbottom=True)
    axes.flat[-1].axis("off")
    fig.suptitle(f"静止立位(100 s) COP変位(AP)のFFT振幅(ハン窓・平均除去・ハイパスなし, {note})", fontsize=13)
    for e in ("png", "svg"):
        fig.savefig(HERE / f"quiet_stance_cop_fft_all_panels{suffix}.{e}", dpi=160)

fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
for i, (label, (f, a)) in enumerate(spec.items()):
    ax.plot(f, a, lw=1.6 if i == 0 else .9, color=plt.cm.tab10(i), label=label)
ax.set(xlabel="周波数 [Hz]", ylabel="振幅ゲイン [mm]", xlim=(0, 1)); ax.grid(alpha=.3); ax.legend()
ax.set_title("静止立位(100 s) COP変位(AP)のFFT振幅 7人重ね合わせ")
for e in ("png", "svg"):
    fig.savefig(HERE / f"quiet_stance_cop_fft_all_overlay.{e}", dpi=160)
for l, (f, a) in spec.items():
    m = (f > .02)
    print(l, "ピーク(>0.02Hz)", round(f[m][a[m].argmax()], 2), "Hz", round(a[m].max(), 2), "mm; 0.5-1Hz平均", round(a[(f >= .5) & (f <= 1)].mean(), 2))
