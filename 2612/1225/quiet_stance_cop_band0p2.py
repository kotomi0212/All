"""被験者1(mura)静止立位(100 s)のCOP(AP)生波形に、0.2 Hz付近(0.15〜0.25 Hz)の成分を重ねる。
ゼロ点補正は開始0〜2 sの平均。バンドパスは2次Butterworth・ゼロ位相、成分に生波形の平均を足して表示."""
from pathlib import Path

import matplotlib
import numpy as np
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
src = (HERE / "quiet_stance_cop_lowpass_fft.py").read_text(encoding="utf-8").split("sos = butter")[0]
ns = {"__file__": str(HERE / "quiet_stance_cop_lowpass_fft.py")}
exec(compile(src, "cop", "exec"), ns)
folder, = ns["SAVED"].glob("*_mura_100s_rest_*")
t, x = ns["load_raw_cop"](folder)
x = x - x[t < 2].mean()
band = sosfiltfilt(butter(2, [0.15, 0.25], btype="band", fs=ns["RATE"], output="sos"), x - x.mean(), padlen=len(x) - 1)

plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
fig, ax = plt.subplots(figsize=(13, 4), layout="constrained")
ax.plot(t, x, lw=.7, color="#bc641c", label="COP変位(生波形)")
ax.plot(t, band + x.mean(), lw=2.2, color="#123c6d", label="0.2 Hz付近(0.15〜0.25 Hz)の成分 + 平均")
ax.set(xlabel="時間 [s]", ylabel="COP変位(AP) [mm]", xlim=(0, 100))
ax.grid(alpha=.3); ax.legend(loc="lower right")
fig.suptitle("被験者1 静止立位(100 s) COP変位の生波形に0.2 Hz付近の成分を重ねる(開始0〜2 sの平均でゼロ点補正)", fontsize=13)
for e in ("png", "svg"):
    fig.savefig(HERE / f"quiet_stance_cop_band0p2.{e}", dpi=160)
print("band片側最大", round((band.max() - band.min()) / 2, 2), "mm / 生波形SD", round(x.std(), 2), "bandSD", round(band.std(), 2))
