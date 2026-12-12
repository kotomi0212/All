from pathlib import Path
import numpy as np
import pandas as pd
from analyze import plt

out=Path(__file__).resolve().parent/'target_com_last3'
d=pd.read_csv(out/'trial_frf.csv').sort_values(['trial','frequency_hz'])
w=pd.read_csv(out/'waveforms.csv')
freq=sorted(d.frequency_hz.unique())
assert len(freq)==5 and list(d.trial)==list(np.repeat(np.arange(1,11),5))
assert np.allclose((d.end_s-d.start_s)*d.frequency_hz,3)
start=d.start_s.iloc[0]-2/freq[0]
pos=w.loc[(w.time_s>=start)&(w.time_s<d.end_s.max()),[f'trial_{i:02}_target_displacement_m' for i in range(1,11)]].mean().values*1000
u=(d.visual_real_m_s+1j*d.visual_imag_m_s).values.reshape(10,5)
y=(d.target_real_m+1j*d.target_imag_m).values.reshape(10,5)
rng=np.random.default_rng(1211)
rows=[]
for n in range(1,11):
    weights=rng.multinomial(n,np.ones(10)/10,10000)/n
    h=(weights@(y*u.conj()))/(weights@abs(u)**2)
    for f,a in zip([0,*freq],np.column_stack([weights@pos,50*abs(h)]).T):
        rows.append([n,f,a.mean(),*np.percentile(a,[50,5,95,2.5,97.5])])
df=pd.DataFrame(rows,columns=['n','Hz','mean','median','lo90','hi90','lo95','hi95'])
assert np.isfinite(df.values).all()
df.to_csv(out/'bootstrap_10_mm.csv',index=False)
fig,axes=plt.subplots(3,2,figsize=(13,10),layout='constrained')
for ax,f in zip(axes.flat,[0,*freq]):
    d=df[df.Hz==f]
    ax.axhline(0,color='#bbb',lw=.7)
    ax.vlines(d.n,d.lo95,d.hi95,color='#165677',label='95% CI')
    ax.vlines(d.n,d.lo90,d.hi90,color='#55afbe',lw=6,label='90% CI')
    ax.scatter(d.n,d['mean'],color='#102e48',s=20,label='平均',zorder=4)
    ax.scatter(d.n,d['median'],marker='_',color='#d44c17',s=120,label='中央値',zorder=5)
    ax.set(title=f'{f:g} Hz   |   目標重心の片振幅' if f else '刺激区間の目標重心の平均位置',xticks=range(1,11),ylabel='mm',xlabel='抽出試行数')
    ax.grid(axis='y',alpha=.2)
axes.flat[0].legend(ncol=4,fontsize=8,loc='upper right')
fig.suptitle('目標重心位置   /   保存10試行から各10,000回復元抽出   ・   周波数応答は後半3周期',fontsize=15)
fig.savefig(out/'intervals_10.png',dpi=180)
print(df.tail(6).round(3))
