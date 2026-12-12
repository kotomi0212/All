from pathlib import Path
import sys,numpy as np,pandas as pd
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'1211_seguchi_repeats'))
from analyze_target_com import load,SOURCE,plt,target_signal
from scipy.signal import lfilter
dest=out/'dc_fit'
dest.mkdir(exist_ok=True)
rows=[]; waves={}
for folder in sorted(SOURCE.glob('2026120*_seguchi_*ap_constant*')):
    m,(ct,c,qt,v,*_)=load(folder)
    print(ct[0],ct[-1]); t=np.arange(max(-900,np.ceil(ct[0]*100)),min(9390,np.floor(ct[-1]*100)))/100
    y=1000*target_signal(m,t,ct,c)
    u=1000*np.interp(t,qt,v,left=0)
    for block in m['stimulus']['motion_blocks']:
        a,e=block['analysis_interval_s']
        st=block['motion_interval_s'][0]
        avg=lambda l,r:y[(t>=l)&(t<r)].mean()
        base=avg(st-5,st)
        speed=block['velocity_m_s']*1000
        assert abs(u[(t>=a)&(t<e)].mean()-speed)<.1
        rows.append([folder.name[:8],speed,avg(a,e)-base,avg(e-15,e)-base,avg(e-5,e)-base])
        waves[speed]=(t-st,u,y-base)
dc=pd.DataFrame(rows,columns=['date','v','full','late','last5'])
dc['Kv']=dc.full/dc.v
dc.to_csv(dest/'constant.csv',index=False)
print(dc.round(6).to_string(index=False))
d=pd.read_csv(out/'cycles/summary_ms.csv').query("mode=='tail' and first==3")
f=d.Hz.values;s=2j*np.pi*f
g=(d.re.values+1j*d.im.values)/1000
w=(1000/d.SE.values)**2
tau=np.r_[0,np.geomspace(1e-6,1e4,4001)]
B=-s/(1+tau[:,None]*s)
def solve(k,h=g):
    if k is None:
        b=B-np.average(B.real,axis=1,weights=w)[:,None]
        r=h-np.average(h.real,weights=w)
    else:b=B;r=h-k
    a=np.maximum(0,(b.conj()*r*w).real.sum(1)/(abs(b)**2@w))
    if k is None:k=np.maximum(0,np.average(h.real-B.real*a[:,None],weights=w,axis=1))
    else:k=np.full(len(a),k)
    J=abs(k[:,None]+a[:,None]*B-h)**2@w
    i=J.argmin()
    return [k[i],a[i],tau[i],J[i]],J
q=dc[dc.v.abs()==50]
models={'both':(q.full/q.v).mean(),'forward':float(q[q.v>0].Kv.iloc[0]),'late':(q.late/q.v).mean(),'pooled':dc.v@dc.full/(dc.v@dc.v),'free':None}
pars={n:solve(k)[0] for n,k in models.items()}
print(pars)
def response(u,p):
    k,a,T,_=p
    if T==0:return k*u-a*np.gradient(u,.01)
    z=np.exp(-.01/T)
    return k*u-a*lfilter([1-z],[1,-z],np.diff(u,prepend=u[0])/.01)
def fit(y,h):return 100*(1-np.linalg.norm(y-h)/np.linalg.norm(y-y.mean()))
def rmse(y,h):return np.mean(abs(y-h)**2)**.5
t=np.arange(-1000,13000)/100
data=[]
for folder in sorted(SOURCE.glob('20261212_seguchi_ap_stepped_sine_5cm_s_5cycles_up_*')):
    m,(ct,c,qt,v,*_)=load(folder)
    y=target_signal(m,t,ct,c)
    data.append([np.interp(t,qt,v,left=0),y-y[(t>=-8)&(t< -1)].mean()])
u,y=np.mean(data,0)*1000
sel=(t>=0)&(t<m['stimulus']['duration_s'])
assert np.allclose(y[(t>=-8)&(t<129)],pd.read_csv(out/'pointwise_mm.csv').observed_mean)
metrics=[]
fr=pd.DataFrame(dict(Hz=f,gain_s=abs(g),phase_deg=np.angle(g,deg=True)))
for name,p in pars.items():
    k,a,T,J=p
    h=k-a*s/(1+T*s)
    fr[name+'_gain_s']=abs(h);fr[name+'_phase_deg']=np.angle(h,deg=True)
    est=response(u,p)
    metrics.append([name,*p,fit(g,h),fit(y[sel],est[sel]),rmse(y[sel],est[sel]),rmse(y[sel],0),fit(y[sel]-y[sel].mean(),est[sel]-est[sel].mean())])
table=pd.DataFrame(metrics,columns='case Kv_s Ka_s2 Ta_s J FRF_fit_pct time_fit_pct rmse_mm zero_rmse_mm centered_fit'.split())
print(table.round(6).to_string(index=False))
table.to_csv(dest/'results.csv',index=False);fr.to_csv(dest/'frf.csv',index=False)
plt.rcParams.update({'font.family':'Meiryo','font.size':10})
fig,axs=plt.subplots(3,2,figsize=(14,10),layout='constrained')
ax1,ax2=axs[0]
ax1.scatter(f,abs(g)*1000,color='#122943',label='15試行平均',zorder=6)
ax2.scatter(f,np.angle(g,deg=True),color='#122943',zorder=6)
ax1.set(ylabel='ゲイン [ms]',xticks=f,xlabel='周波数 [Hz]',ylim=(0,15))
ax2.set(ylabel='位相 [°]',xticks=f,xlabel='周波数 [Hz]',ylim=(-110,0))
for ax,v0 in zip(axs[1],[50,-50]):
    tt,uu,yy=waves[v0]
    ax.plot(tt,yy,color='#172c43')
    ax.set(xlim=(-2,35),title=f'等速刺激 {v0:+} mm/s',ylabel='目標重心変位 [mm]',xlabel='ランプ開始から [s]')
    for x in [0,31]:ax.axvspan(x,x+1,color='#e4ecf4')
for ax,lim in zip(axs[2],[(53,78),(78,117.17)]):
    ax.plot(t,y,color='#172c43')
    ax.set(xlim=lim,title='周期刺激　15試行平均',ylabel='目標重心変位 [mm]',xlabel='刺激開始から [s]')
for name,col,label,ls in [('forward','#8b68ad','前方向固定',':'),('both','#ce5016','前後差固定','-'),('free','#007c7b','自由','--')]:
    p=pars[name];k,a,T,J=p
    ff=np.linspace(.1,.5,200);r=2j*np.pi*ff
    h=k-a*r/(1+T*r)
    opts=dict(color=col,ls=ls,lw=1.8)
    ax1.plot(ff,abs(h)*1000,label=label,**opts);ax2.plot(ff,np.angle(h,deg=True),**opts)
    for ax,v0 in zip(axs[1],[50,-50]):
        tt,uu,yy=waves[v0]
        ax.plot(tt,response(uu,p),**opts)
    for ax in axs[2]:ax.plot(t,response(u,p),**opts)
for ax in axs[1]:ax.set_ylim(-1.2,1.2)
for ax in axs[2]:ax.set_ylim(-1.1,1.5)
for ax in axs.flat:ax.grid(alpha=.23)
ax1.legend(ncol=2,fontsize=9)
fig.suptitle('視覚速度 → 目標重心変位　｜　黒は実測から逆推定した応答、色線はモデル予測',fontsize=15)
fig.savefig(dest/'comparison.png',dpi=165)
fig.savefig(out.parent.parent/'tmp/dcpreview.png',dpi=48)

for v0 in [50,-50]:
    tt,uu,yy=waves[v0]
    for l,r in [(0,1),(0,5),(1,31)]:
        mask=(tt>=l)&(tt<r)
        h=response(uu,pars['both'])
        print(v0,l,r,yy[mask].mean(),h[mask].mean(),rmse(yy[mask],h[mask]))
print('zero tau J',solve(models['both'])[1][0])
