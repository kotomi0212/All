from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Meiryo','font.size':10})
out=Path(__file__).resolve().parent
a=pd.read_csv(out.parent/'1211_seguchi_repeats/target_com_last3/group_frf.csv')
b=pd.read_csv(out/'bode.csv')
keys=['gain_s','phase_deg','coherence']
groups=[[(a.frequency_hz,a[[p+'_'+k for k in keys]].values) for p in ['all','early','late']],
        [(d.Hz,d[keys].values) for _,d in b.groupby('trials',sort=False)]]
labels=[['全10試行','前半5試行','後半5試行'],['全15試行','前半5試行','中盤5試行','後半5試行']]
ticks=[np.linspace(0,.020,11),np.arange(-140,1,20),np.linspace(0,1,6)]
for cols,name in [([0,1],'compare'),([0],'10'),([1],'15')]:
    n=len(cols)
    fig,axes=plt.subplots(3,n,figsize=(6*n,8.8),squeeze=False)
    fig.subplots_adjust(left=.15/n,right=1-.03/n,top=.95,bottom=.07,hspace=.19,wspace=.18/.82)
    for j,c in enumerate(cols):
        axes[0,j].set_title(['12月11日　10試行（001–010）','12月12日　15試行（011–025）'][c])
        for i,ax in enumerate(axes[:,j]):
            for (f,v),lab,col,m in zip(groups[c],labels[c],['#123c6d','#bc641c','#1a806e','#895cab'],'o^sD'):
                assert np.allclose(f,np.arange(1,6)/10) and np.all((v[:,i]>=ticks[i][0])&(v[:,i]<=ticks[i][-1]))
                full=lab.startswith('全')
                ax.plot(f,v[:,i],marker=m,label=lab+'平均' if full else lab,
                        color='#092e58' if full else col,lw=2.7 if full else 1.15,
                        ls='none' if i==1 else ('-' if full else '--'),
                        ms=8 if full else 5.5,mfc='#092e58' if full else 'white',
                        mec='white' if full else col,mew=.85 if full else 1.25,
                        alpha=1 if full else .85,zorder=5 if full else 3)
            ax.set(xlim=(.075,.525),xticks=np.arange(1,6)/10,yticks=ticks[i],ylim=(ticks[i][0],ticks[i][-1]),ylabel=['ゲイン [s]','位相 [deg]','試行間コヒーレンス'][i])
            ax.grid(alpha=.25)
        legend=axes[0,j].legend(loc='upper right',fontsize=8,handlelength=2.6)
        legend.get_texts()[0].set_weight('bold')
        legend.get_texts()[0].set_color('#092e58')
        axes[2,j].set_xlabel('提示周波数 [Hz]')
    fig.savefig(out/f'bode_{name}.png',dpi=180)
    if n==2: fig.savefig(out.parent.parent/'tmp/bode_compare_preview.png',dpi=55)
    plt.close(fig)

