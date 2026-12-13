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
        v=block['velocity_m_s']*1000
        mask=(t>=e-15)&(t<e)
        assert mask.sum()==1500 and abs(u[mask].mean()-v)<.1
        waves[v]=y[mask]
        if v>0: print(v,e-15,e)
v=np.array(sorted(k for k in waves if k>0))
plus,minus=[np.array([waves[sign*x] for x in v]) for sign in [1,-1]]
p,n=plus.mean(1),minus.mean(1)
h=(p-n)/2
d=pd.DataFrame(dict(speed_mm_s=v,forward_mm=p,backward_mm=n,offset_mm=(p+n)/2,half_diff_mm=h,Kv_s=h/v))
d.to_csv(dest/'late_only.csv',index=False)
print(d.round(7))
fig,ax=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
results=[]
for key,X in [('zero',np.zeros((5,1))),('linear',v[:,None]),('direction',np.ones((5,1))),('direction_linear',np.c_[np.ones(5),v])]:
    fit=lambda k:np.linalg.lstsq(X[k],h[k],rcond=None)[0]
    b=fit(slice(None))
    pred=np.array([X[i]@fit(v!=x) for i,x in enumerate(v)])
    rmse=lambda z:np.mean((h-z)**2)**.5
    results.append([key,b[0],b[-1],rmse(X@b),rmse(pred)])
    print(key,b,rmse(X@b),rmse(pred))
    if key=='linear':K=b[0]
pd.DataFrame(results,columns=['model','coef1','coef_last','rmse_mm','cv_rmse_mm']).to_csv(dest/'late_models.csv',index=False)
for i,x in enumerate(v):
    ax[0].plot(np.arange(1500)/100,(plus[i]-minus[i])/2,label=f'{x/10:g} cm/s')
ax[0].legend(ncol=3,fontsize=8)
ax[0].set(xlabel='後半15秒の開始から [s]',ylabel='前後差の半分 [mm]',title='前後方向を同じ経過時間で比較')
ax[1].scatter(v/10,h,color='#123c6d',s=50,label='15秒平均')
ax[1].plot(v/10,K*v,color='#c34c1d',label='比例モデル')
ax[1].axhline(h.mean(),color='teal',ls='--',label='方向のみのモデル')
ax[1].set(xscale='log',xticks=v/10,xticklabels=[5,10,50,100,500],xlabel='速度の絶対値 [cm/s]（対数軸）',ylabel='前後差の半分 [mm]',title='速度と定常応答の関係')
ax[1].legend(fontsize=9)
for a in ax:a.grid(alpha=.2);a.axhline(0,color='grey',lw=.7)
fig.suptitle('seguchi　｜　等速後半15秒のみ・刺激前の基準補正なし')
fig.savefig(dest/'late_only.png',dpi=180)
