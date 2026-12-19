"""Trial subsets and exact empirical bootstrap of stimulus-locked amplitude."""
from itertools import combinations, product
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent/'results'
data=pd.read_csv(out/'by_trial.csv')
plt.rcParams.update({'font.family':'Meiryo','font.size':10})
fig,axes=plt.subplots(1,3,figsize=(12,4.6),layout='constrained')
rows=[]
for ax,key,title in zip(axes,['target','COM','imu2'],['目標重心 [mm]','推定重心 [mm]','頭部IMU・Z [count]']):
    d=data[data.signal==key].sort_values('trial')
    assert list(d.trial)==list(range(30,36))
    z=d.amplitude.to_numpy()*np.exp(1j*np.deg2rad(d.phase_deg.to_numpy()))
    for n in range(1,7):
        sub=abs(z[np.array(list(combinations(range(6),n)))].mean(1))
        boot=abs(z[np.array(list(product(range(6),repeat=n)))].mean(1))
        lo,hi=np.quantile(boot,[.025,.975],method='inverted_cdf')
        rows.append(dict(signal=key,n=n,cumulative=abs(z[:n].mean()),minimum=sub.min(),maximum=sub.max(),
            boot_low=lo,boot_high=hi,boot_sd=boot.std(),relative_sd_pct=100*boot.std()/abs(z.mean())))
        ax.scatter(np.full(len(sub),n),sub,s=18,color='#ad521f',alpha=.65,zorder=3,label='全組み合わせ' if n==1 else None)
    s=pd.DataFrame(rows[-6:])
    ax.fill_between(s.n.to_numpy(),s.boot_low.to_numpy(),s.boot_high.to_numpy(),color='#dceaf2',label='復元抽出の中央95%')
    ax.plot(s.n,s.cumulative,'o-',color='#12466a',lw=2,label='計測順の累積平均',zorder=4)
    ax.set(title=title,xlabel='平均に使う試行数',xticks=range(1,7),ylim=(0,None))
    ax.grid(axis='y',alpha=.25)
    ax.spines[['top','right']].set_visible(False)
fig.suptitle('0.2 Hzの同期振幅   ｜   1試行15周期で固定、030〜035を使用',fontsize=15)
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False)
fig.savefig(out/'trial_count.png',dpi=155)
table=pd.DataFrame(rows)
table.to_csv(out/'trial_count.csv',index=False)
print(table.round(4).to_string(index=False))

