from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
dest=out/'identification'
dest.mkdir(exist_ok=True)
d=pd.read_csv(out/'cycles/summary_ms.csv').query("mode=='tail' and first==3")
f=d.Hz.values
g=(d.re.values+1j*d.im.values)/1000
se=d.SE.values/1000
def model(p,f):
    k,fn,z,t=p
    r=1j*f/fn
    return k*r/(1+2*z*r+r*r)*np.exp(-2j*np.pi*f*t)
def fit(ix,y=g,w=se):
    def fun(p):
        e=((model(p,f)-y)/w)[ix]
        return np.r_[e.real,e.imag]
    fits=[least_squares(fun,[k,n,.8,t],bounds=([-np.inf,.025,.25,0],[np.inf,2,4,1]),x_scale='jac') for k in [-.03,.03] for n in [.08,.3,.8] for t in [.05,.45,.9]]
    return min(fits,key=lambda a:a.cost).x
allf=np.ones(5,bool)
ps=[fit(allf),fit(f!=.2),fit(allf,w=se*0+1)]
for p in ps:
    h=model(p,f)
    print(p,abs(h)*1000,np.angle(h,deg=True),abs(h-g)/se)
s=2j*np.pi*f
def derivative(y,ix):
    return -np.sum((s[ix].conj()*y[...,ix]).real/se[ix]**2,axis=-1)/np.sum(abs(s[ix]/se[ix])**2)
a=derivative(g,allf)
b=np.average(g.real,weights=se**-2)
tr=pd.read_csv(out/'cycles/trials_ms.csv').query("mode=='tail' and first==3")
X=(tr.re.values+1j*tr.im.values).reshape(5,15)/1000
assert np.allclose(g,X.mean(1))
w=np.random.default_rng(1212).multinomial(15,np.ones(15)/15,10000)/15
boot=w@X.T
print('a, CI, no .2, b, CI',a,np.percentile(derivative(boot,allf),[2.5,97.5]),derivative(g,f!=.2),b,np.percentile(np.average(boot.real,axis=1,weights=se**-2),[2.5,97.5]))
pred=np.array([-a*s,b-a*s,model(ps[0],f)])
cv=np.empty_like(pred)
for j in range(5):
    ix=f!=f[j]
    z=-derivative(g,ix)*s[j]
    cv[:,j]=[z,z+np.average(g.real[ix],weights=se[ix]**-2),model(fit(ix),f[j])]
for h in [pred,cv]:
    print('J,rmse_ms',np.sum(abs((h-g)/se)**2,axis=1),np.sqrt(np.mean(abs(h-g)**2,axis=1))*1000)
tab=pd.DataFrame(dict(Hz=f,gain_s=abs(g),phase_deg=np.angle(g,deg=True),se_s=se,coherence=d.coherence.values))
for name,h,v in zip(['D','PD','BP'],pred,cv):
    tab[name+'_gain_s']=abs(h)
    tab[name+'_phase_deg']=np.angle(h,deg=True)
    tab[name+'_error_SE']=abs(h-g)/se
    tab[name+'_heldout_error_SE']=abs(v-g)/se
tab.to_csv(dest/'predictions.csv',index=False)
print(tab.iloc[:,:8].round(5))
pd.DataFrame(ps,index=['weighted','omit_02','unweighted'],columns=['K_s','fn_Hz','zeta','delay_s']).to_csv(dest/'bandpass.csv')
plt.rcParams['font.family']='Meiryo'
fig,axes=plt.subplots(3,1,figsize=(8,8),layout='constrained')
ff=np.linspace(.1,.5,300)
for ax,func,label in zip(axes,[abs,lambda h:np.angle(h,deg=True)],['ゲイン [s]','位相 [°]']):
    ax.plot(ff,func(-a*2j*np.pi*ff),color='#c25416',lw=2,label='微分近似')
    ax.plot(ff,func(model(ps[0],ff)),color='#008478',ls='--',lw=2,label='2次＋むだ時間')
    ax.scatter(f,func(g),s=64,color='#10345b',zorder=5,label='15試行の複素平均')
    ax.set_ylabel(label)
axes[0].legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3)
axes[0].set_ylim(bottom=0)
axes[1].set_ylim(-110,0)
axes[2].bar(f-.009,abs(pred[0]-g)/se,width=.018,color='#c25416')
axes[2].bar(f+.009,abs(pred[2]-g)/se,width=.018,color='#008478')
axes[2].set(ylabel='複素誤差 / SE',xlabel='提示周波数 [Hz]')
for ax in axes:
    ax.set(xticks=f,xlim=(.065,.535))
    ax.grid(alpha=.2)
    ax.set_axisbelow(True)
fig.suptitle('視覚速度 → 目標重心変位   |   後半3周期・15試行')
fig.savefig(dest/'fit.png',dpi=180)
fig.savefig(out.parent.parent/'tmp/id_preview.png',dpi=55)
