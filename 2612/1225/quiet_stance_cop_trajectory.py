"""被験者1(mura)静止立位(100 s)のCOP軌跡(スタビログラム: ML-AP平面)。平均を引いてゼロ点補正."""
import json
from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SAVED = HERE.parents[1] / "research_sync" / "recordings" / "saved"
plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
folder, = SAVED.glob("*_mura_100s_rest_*")
n = folder.name
meta = json.loads((folder / f"{n}_metadata.json").read_text(encoding="utf-8-sig"))
b = pd.read_csv(folder / f"{n}_combalance.csv")
ob = -float(meta["device_parameters"]["FpAz0"])
fz = b.sensor_Fz_N.to_numpy()
ap = 1000 * (b.sensor_Mx_Nm - ob * b.sensor_Fy_N).to_numpy() / fz
ml = 1000 * (b.sensor_My_Nm + ob * b.sensor_Fx_N).to_numpy() / fz
t = b.pc_estimated_sample_time_s.to_numpy(); t = t - t[0]
z = t < 2
ap -= ap[z].mean(); ml -= ml[z].mean()   # ゼロ点補正(開始0〜2 sの平均を原点へ)
lim = 1.05 * max(abs(ap).max(), abs(ml).max())

fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
ax.plot(ml, ap, lw=.6, color="#bc641c")
ax.plot(0, 0, "+", color="red", ms=12, mew=2, label="原点(開始0〜2 sの平均)")
ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xlabel="COP 左右(ML) [mm]", ylabel="COP 前後(AP) [mm]")
ax.grid(alpha=.3); ax.legend(loc="upper right")
ax.set_title("被験者1 静止立位(100 s) COP軌跡(開始0〜2 sの平均でゼロ点補正)")
for e in ("png", "svg"):
    fig.savefig(HERE / f"quiet_stance_cop_trajectory.{e}", dpi=160)
print(len(t), np.ptp(ml), np.ptp(ap))
