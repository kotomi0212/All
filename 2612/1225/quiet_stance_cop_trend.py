"""被験者1(mura)静止立位COP(AP)変位に、直流成分(全体平均)と0.05 Hzトレンドを重ねる。ゼロ点補正は開始0〜2 sの平均."""
from pathlib import Path
import matplotlib
import numpy as np
from scipy.signal import butter, sosfiltfilt
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ns = {"__file__": str(HERE / "quiet_stance_cop_lowpass_fft.py")}
exec(compile((HERE / "quiet_stance_cop_lowpass_fft.py").read_text(encoding="utf-8").split("sos = butter")[0], "cop", "exec"), ns)
folder, = ns["SAVED"].glob("*_mura_100s_rest_*")
t, x = ns["load_raw_cop"](folder)
x = x - x[t < 2].mean()
RATE = ns["RATE"]
dc = x.mean()
trend = sosfiltfilt(butter(4, 0.05, btype="low", fs=RATE, output="sos"), x, padlen=len(x) - 1)

plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
fig, ax = plt.subplots(figsize=(13, 4.5), layout="constrained")
ax.plot(t, x, lw=.6, color="#8ba2b1", label="COP変位(生波形)")
ax.axhline(dc, color="#123c6d", lw=1.6, ls="--", label=f"直流成分(平均 {dc:.1f} mm)")
ax.plot(t, trend, lw=2.2, color="#bc641c", label="0.05 Hzトレンド(4次ローパス・ゼロ位相)")
ax.set(xlabel="時間 [s]", ylabel="COP変位(AP) [mm]", xlim=(0, 100))
ax.grid(alpha=.3); ax.legend(loc="lower right")
fig.suptitle("被験者1 静止立位(100 s) COP変位に直流成分と0.05 Hzトレンドを重ねる(開始0〜2 sの平均でゼロ点補正)", fontsize=12)
for e in ("png", "svg"):
    fig.savefig(HERE / f"quiet_stance_cop_trend.{e}", dpi=160)
