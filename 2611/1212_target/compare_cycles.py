from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family']='Meiryo'
out=Path(__file__).resolve().parent
dirs=[out/'cycles_11',out/'cycles']
fig,axes=plt.subplots(4,2,figsize=(11,10),sharey='row',layout='constrained')
fig2,ax=plt.subplots(figsize=(7,6),layout='constrained')
rng=np.random.default_rng(1212)
boots=[]
for p,n,c,m,label in zip(dirs,[10,15],['#104b77','#c65319'],['o','^'],['12/11　10試行','12/12　15試行']):
    d=pd.read_csv(p/'summary_ms.csv')
    g=pd.read_csv(p/'trials_ms.csv')
    q=g.query("mode=='tail' and first==3")
    z=(q.re.values+1j*q.im.values).reshape(5,n)
    boots.append((rng.multinomial(n,np.ones(n)/n,10000)/n)@z.T)
    ax.scatter(z[1].real,z[1].imag,color=c,marker=m,label=label,s=46)
    h=z[1].mean()
    ax.plot([0,h.real],[0,h.imag],color=c,lw=2)
    ax.scatter(h.real,h.imag,color=c,marker='*',s=320,edgecolor='white',zorder=6)
    for j,mode in enumerate(['cycle','tail']):
        r=d[(d.Hz==.2)&(d['mode']==mode)]
        for a,key,y in zip(axes[:,j],['gain','phase','coherence','SE'],['ゲイン [ms]','位相 [°]','試行間コヒーレンス','複素平均のSE [ms]']):
            a.plot(r['first'],r[key],color=c,marker=m,label=label)
            a.set_xticks(range(1,6),list('12345') if not j else ['全5','後半4','後半3','後半2','最終1'])
            if not j:a.set_ylabel(y)
            a.grid(alpha=.2)
axes[0,0].legend(ncol=2,fontsize=9,loc='lower left')
axes[0,0].set_ylim(0,15)
axes[2,0].set_ylim(0,1)
axes[3,0].set_ylim(bottom=0)
axes[0,0].set_title('0.2 Hz　各周期を独立に推定')
axes[0,1].set_title('0.2 Hz　解析に使う周期数を変更')
fig.savefig(dirs[0]/'compare.png',dpi=150)
ax.set(aspect='equal',xlabel='Re G [ms]',ylabel='Im G [ms]',title='0.2 Hz　後半3周期　｜　星印は各日の複素平均')
ax.legend();ax.grid(alpha=.2);ax.axhline(0,color='gray',lw=.6);ax.axvline(0,color='gray',lw=.6)
fig2.savefig(dirs[0]/'compare_complex.png',dpi=150)
diff=boots[1]-boots[0]
a,b=[pd.read_csv(p/'summary_ms.csv').query("mode=='tail' and first==3") for p in dirs]
r=pd.DataFrame(dict(Hz=a.Hz,phase_diff=b.phase-a.phase))
for key,data in [('re',diff.real),('im',diff.imag)]:
    r[key]=b[key]-a[key]
    r[key+'_lo'],r[key+'_hi']=np.percentile(data,[2.5,97.5],axis=0)
print(r.round(2))
r.to_csv(dirs[0]/'difference_ms.csv',index=False)
