"""Plot 12 planar COP trajectories, colored by stimulus elapsed time."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[1] / 'research_sync/recordings/saved'
OUT = ROOT / 'cop_trajectories_kishi_onishi'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Meiryo', 'font.size':10})
folders = [p for subject in ('kishi','onishi') for p in (sorted(SOURCE.glob(f'20261129_{subject}_100s_sweep_*'), key=lambda p:p.name.split('_sweep_')[1].rsplit('_',1)[0]) + sorted(SOURCE.glob(f'20261129_{subject}_100s_rest_*')))]
assert len(folders) == 10
trials=[]
for folder in folders:
    name=folder.name
    meta=json.loads((folder/f'{name}_metadata.json').read_text(encoding='utf-8-sig'))
    assert meta['termination']=='complete'
    q=pd.read_csv(folder/f'{name}_quest.csv',usecols=['pc_mapped_time_s','stimulus_elapsed_s'])
    b=pd.read_csv(folder/f'{name}_combalance.csv',usecols=['pc_estimated_sample_time_s','sensor_Fx_N','sensor_Fy_N','sensor_Fz_N','sensor_Mx_Nm','sensor_My_Nm'])
    qt=q.pc_mapped_time_s.to_numpy()
    slope,offset=np.polyfit(qt-qt[0],q.stimulus_elapsed_s,1)
    t=(b.pc_estimated_sample_time_s.to_numpy()-qt[0])*slope+offset
    z=-float(meta['device_parameters']['FpAz0'])
    # Translate sensor moments to plate contact plane; AP positive matches local convention.
    x=1000*(-b.sensor_My_Nm+z*b.sensor_Fx_N)/b.sensor_Fz_N
    y=1000*(b.sensor_Mx_Nm-z*b.sensor_Fy_N)/b.sensor_Fz_N
    mask=(t>=0)&(t<=100)&(b.sensor_Fz_N.to_numpy()>20)
    a=np.c_[t[mask],x.to_numpy()[mask],y.to_numpy()[mask]]
    assert np.isfinite(a).all() and np.all(np.diff(a[:,0])>0) and len(a)>9900
    pd.DataFrame(a,columns=['stimulus_elapsed_s','cop_ml_mm','cop_ap_mm']).to_csv(OUT/f'{name}_cop.csv',index=False)
    trials.append((name,a))

norm=Normalize(0,100)
allxy=np.concatenate([a[:,1:] for _,a in trials])
mins=allxy.min(axis=0); maxs=allxy.max(axis=0)
center=(mins+maxs)/2
half=max(maxs-mins)/2*1.08

def draw(ax,name,a):
    points=a[:,1:]
    lc=LineCollection(np.stack([points[:-1],points[1:]],axis=1),cmap='viridis',norm=norm,linewidths=.65)
    lc.set_array((a[:-1,0]+a[1:,0])/2)
    ax.add_collection(lc)
    ax.set(xlim=(center[0]-half,center[0]+half),ylim=(center[1]-half,center[1]+half),aspect='equal',title=name.replace('20261129_','').replace('_100s_sweep_',' | ').replace('_100s_rest_',' | 静止立位 '),xlabel='左右 COP [mm]',ylabel='前後 COP [mm]')
    ax.grid(alpha=.18)
    return lc

fig,axes=plt.subplots(2,5,figsize=(20,8),layout='constrained')
for ax,(name,a) in zip(axes.flat,trials):
    lc=draw(ax,name,a)
fig.colorbar(lc,ax=axes.ravel().tolist(),label='試行開始からの時間 [s]',shrink=.85,pad=.02)
fig.suptitle('kishi・onishi 2026-11-29｜COP軌跡：スイープ＋静止立位（0–100秒）',fontsize=16)
fig.savefig(OUT/'all_10_cop_trajectories_with_rest.png',dpi=180)
plt.close(fig)
for name,a in trials:
    fig,ax=plt.subplots(figsize=(7,6),layout='constrained')
    lc=draw(ax,name,a)
    fig.colorbar(lc,ax=ax,label='試行開始からの時間 [s]')
    fig.savefig(OUT/f'{name}.png',dpi=160)
    plt.close(fig)
(OUT/'method.json').write_text(json.dumps(dict(source=str(SOURCE),interval_s=[0,100],processing='Native 100 Hz samples, no filtering, no centering; common equal-aspect position axes and common time color scale.',cop_ml_mm='1000*(-My + z*Fx)/Fz',cop_ap_mm='1000*(Mx - z*Fy)/Fz',z='-FpAz0, contact plane correction in meters',axis_note='AP positive follows research_sync local convention; ML sign is negative sensor My convention.',trials=[n for n,a in trials]),ensure_ascii=False,indent=2),encoding='utf-8')
print(OUT/'all_10_cop_trajectories_with_rest.png')
print('10 trials; finite coordinates; monotonic timestamps; >9900 samples/trial verified')


