"""被験者1(mura)の静止立位 COM・COP(AP)のFFT振幅を0〜1 Hzで重ねる."""
import importlib.util, sys, types
from pathlib import Path
import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
def load(name):
    src = (HERE / name).read_text(encoding="utf-8").split("sos = butter")[0]  # 関数定義部のみ
    ns = {"__file__": str(HERE / name)}
    exec(compile(src, name, "exec"), ns)
    folder, = ns["SAVED"].glob("*_mura_100s_rest_*")
    t, x = ns[[k for k in ns if k.startswith("load_raw_")][0]](folder)
    return x - x.mean(), ns["DT"]

plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
for fn, lab, c in (("quiet_stance_com_lowpass_fft.py", "COM", "#123c6d"),
                   ("quiet_stance_cop_lowpass_fft.py", "COP", "#bc641c")):
    x, dt = load(fn)
    w = np.hanning(len(x))
    ax.plot(np.fft.rfftfreq(len(x), dt), np.abs(np.fft.rfft(x * w)) * 2 / w.sum(), lw=1.2, color=c, label=lab)
ax.set(xlabel="周波数 [Hz]", ylabel="振幅ゲイン [mm]", xlim=(0, 1))
ax.grid(alpha=.3); ax.legend()
ax.set_title("被験者1 静止立位(100 s) COM・COP(AP)のFFT振幅(ハン窓・平均除去・ハイパスなし)")
for e in ("png", "svg"):
    fig.savefig(HERE / f"quiet_stance_com_cop_fft_0to1Hz.{e}", dpi=160)
