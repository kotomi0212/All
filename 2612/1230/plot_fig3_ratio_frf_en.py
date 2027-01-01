import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
H=Path(__file__).resolve().parent; R=pd.read_csv(H/"kishi_cop_ratio_vs_frf.csv")
plt.rcParams["font.family"]="Times New Roman"; plt.rcParams["font.size"]=10
fig,ax=plt.subplots(3,1,figsize=(7.2,6.4),sharex=True)
ax[0].plot(R.f,R.ratio,"g-o",ms=4); ax[0].axhline(1,c="gray",lw=.8); ax[0].set_ylabel("COP amplitude ratio\n(space-fixed / head-fixed)")
ax[1].plot(R.f,R.frf_gain,"k-o",ms=4); ax[1].set_ylabel("Gain [mm/(m/s)]")
ax[2].plot(R.f,R.frf_coh,"k-o",ms=4); ax[2].axhline(.029,c="gray",ls="--",lw=.8); ax[2].set_ylabel("Coherence"); ax[2].set_xlabel("Frequency [Hz] (1/3-octave band center)")
for a in ax: a.grid(alpha=.3); a.axvspan(.1,.2,color="orange",alpha=.12)
fig.tight_layout(); fig.savefig(H/"fig3_ratio_frf_en.png",dpi=220)
