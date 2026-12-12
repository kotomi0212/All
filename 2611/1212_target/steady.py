from pathlib import Path
import sys,numpy as np,pandas as pd
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'1211_seguchi_repeats'))
from analyze_target_com import load,SOURCE,plt,target_signal
from scipy.signal import lfilter
dest=out/'steady'
dest.mkdir(exist_ok=True)
rows=[]; waves={}
for folder in sorted(SOURCE.glob('2026120*_seguchi_*ap_constant*')):
    m,(ct,c,qt,v,*_)=load(folder)
    assert m['participant']['subject']=='seguchi'
    t=np.arange(max(-900,np.ceil(ct[0]*100)),min(9390,np.floor(ct[-1]*100)))/100
    y=1000*target_signal(m,t,ct,c)
    u=1000*np.interp(t,qt,v,left=0)
    for block in m['stimulus']['motion_blocks']:
        a,e=block['analysis_interval_s']
        st=block['motion_interval_s'][0]
        avg=lambda l,r:y[(t>=l)&(t<r)].mean()
        base=avg(st-5,st)
        speed=block['velocity_m_s']*1000
        assert abs(u[(t>=a)&(t<e)].mean()-speed)<.1
        assert np.isclose(e-a,30)
        bins=[avg(a+j,a+j+5)-base for j in range(0,30,5)]
        rows.append([folder.name[:8],speed,base,*bins,avg(a,e)-base,avg(e-15,e)-base,avg(e-10,e)-base,avg(e-15,e)-avg(st-3,st),avg(e-10,e)-avg(e-20,e-10)])
        waves[speed]=(t-a,y-base)
d=pd.DataFrame(rows,columns=['day','v','base',*[f'b{i}' for i in range(6)],'full','late','final10','base3','change'])
d['subject']='seguchi'
d['speed']=abs(d.v)
d=d.sort_values(['speed','v'],ascending=[True,False])
assert len(d)==10 and np.isfinite(d.select_dtypes('number')).all().all()
d.to_csv(dest/'plateaus.csv',index=False)
v=d.v.values
pairs=[];fits=[]
for name in ['late','full','final10','base3']:
    z=d[name].values
    for u,p,n in zip(v[::2],z[::2],z[1::2]):
        pairs.append([name,u,p,n,(p+n)/2,(p-n)/2,(p-n)/(2*u)])
    for model,X in [('zero',np.zeros((10,1))),('linear',v[:,None]),('offset',np.ones((10,1))),('offset_linear',np.c_[np.ones(10),v]),('direction',np.sign(v[:,None]))]:
        def fit(k): return np.linalg.lstsq(X[k],z[k],rcond=None)[0]
        coef=fit(slice(None))
        pred=np.array([X[i]@fit(abs(v)!=abs(u)) for i,u in enumerate(v)])
        rms=lambda e: np.sqrt(np.mean(e**2))
        fits.append([name,model,coef[0],coef[-1],rms(z-X@coef),rms(z-pred)])
p=pd.DataFrame(pairs,columns='window speed plus minus common odd K_s'.split())
r=pd.DataFrame(fits,columns='window model first_coef last_coef train_rmse cv_rmse'.split())
p.to_csv(dest/'pairs.csv',index=False)
r.to_csv(dest/'models.csv',index=False)
print(d[['v','late','change','base3']].round(4).to_string(index=False))
print(p.iloc[:5].round(7).to_string(index=False))
print(r.iloc[:5].round(8).to_string(index=False))
print(r.pivot(index='window',columns='model',values='cv_rmse').round(4))
d['absolute']=d.base+d.late
print(d[['v','base','absolute']].round(4).to_string(index=False))
print(r.iloc[1])
fig,axes=plt.subplots(5,2,figsize=(13,11),sharex=True,sharey=False,layout='constrained')
for ax,row in zip(axes.flat,d.itertuples()):
    t,y=waves[row.v]
    ax.axvspan(-6,-1,color='#e7edf4')
    ax.axvspan(15,30,color='#e1f4ed')
    ax.axhline(0,color='#556979',lw=.7)
    ax.plot(t,y,color='#174a68',lw=1)
    ax.hlines(row.late,15,30,color='#cf5115',lw=2)
    ax.set(xlim=(-6,31),ylim=(-4.1,4.1) if row.v>0 else (-1.6,1.6),title=f'{row.v/10:+g} cm/s    |    {row.late:+.3f} mm')
    ax.grid(alpha=.2)
    inside=(t>=-6)&(t<=31)
    print(round(abs(y[inside]).max(),2))
for ax in axes[:,0]:ax.set_ylabel('Δp [mm]')
for ax in axes[-1]:ax.set_xlabel('等速開始からの時間 [s]')
fig.suptitle('seguchi　｜　目標重心変位　｜　灰青は基準5秒、薄緑は等速後半15秒、橙線はその平均')
fig.savefig(dest/'traces.png',dpi=150)
for ax in axes.flat:ax.set(xlim=(0,30),ylim=(-1.5,1.5))
fig.suptitle('seguchi　｜　等速区間の拡大　｜　薄緑は後半15秒、橙線はその平均')
fig.savefig(dest/'detail.png',dpi=150)
fig,axes=plt.subplots(2,1,figsize=(9,6),layout='constrained')
a=p.iloc[:5];x=np.arange(5)
for ax in axes:
    ax.axhline(0,color='#789',lw=.8)
    ax.set(xticks=x,xticklabels=[5,10,50,100,500],ylabel='Δp [mm]')
    ax.grid(alpha=.18)
axes[0].scatter(x-.07,a.plus,label='前方向',color='#143f68',s=55)
axes[0].scatter(x+.07,a.minus,label='後方向',color='#c75714',marker='^',s=55)
axes[0].plot(x,a.common,'_',ms=22,mew=2,color='#008471',label='前後平均')
axes[0].set_title('seguchi　｜　等速後半15秒の平均変位')
for j,(key,lab) in enumerate(zip(['late','full','final10','base3'],['後半15秒','全30秒','最後10秒','後半15秒・基準3秒'])):
    axes[1].scatter(x+(j-1.5)*.08,p[p.window==key].odd,marker='os^D'[j],s=40,label=lab)
axes[1].set(title='方向による変位差の半分　（前方向 − 後方向）/ 2',xlabel='速度の大きさ [cm/s]（各条件を等間隔で表示）',ylim=(-.24,.14))
axes[0].set_ylim(-.54,.3)
axes[1].set_ylim(-.3,.14)
for ax in axes:ax.legend(ncol=4,fontsize=9,loc='lower center')
fig.savefig(dest/'steady.png',dpi=175)
fig.savefig(out.parent.parent/'tmp/stcheck.png',dpi=60)


