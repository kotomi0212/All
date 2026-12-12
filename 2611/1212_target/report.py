from pathlib import Path
import sys
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'1211_seguchi_repeats'))
from analyze_target_com import target_signal, load, SOURCE, np, pd, plt, fit
from plot_grid_ap_com import source_file
from scipy.signal import butter,sosfiltfilt

waves=[]; coeff=[]; rows=[]
t=np.arange(-1000,13000)/100
base=(t>=-8)&(t< -1)
show=(t>=-8)&(t<129)
for i,p in enumerate(sorted(SOURCE.glob('20261212_seguchi_ap_stepped_sine_5cm_s_5cycles_up_*')),11):
    m,(ct,c,qt,v,x,*_)=load(p)
    assert m['participant']['trial_number']==i
    blocks=m['stimulus']['frequency_blocks']
    if i==11: ref=blocks
    assert blocks==ref
    b=pd.read_csv(source_file(p,'combalance.csv'))
    cop=((b.sensor_Mx_Nm+float(m['device_parameters']['FpAz0'])*b.sensor_Fy_N)/b.sensor_Fz_N).to_numpy()
    def center(a): return a-a[base].mean()
    y=center(target_signal(m,t,ct,c))
    cp=center(sosfiltfilt(butter(4,5,fs=100,output='sos'),np.interp(t,ct,cop)))
    u=np.interp(t,qt,v,left=0)
    waves.append(1000*np.array([np.interp(t,qt,x,left=0),u,cp,np.gradient(cp,.01),center(np.interp(t,ct,c)),y])[:,show])
    zs=[]
    for block in blocks:
        f=block['frequency_hz']
        a,end=block['analysis_interval_s']
        k=(t>=a+2/f)&(t<end)
        z,h,r,_=fit(t[k],u[k],y[k],f)
        assert r[0]>.999
        zs.append(z)
        rows.append([i,f,abs(z[1])*1000,abs(h),np.angle(h,deg=True)])
    coeff.append(zs)
assert len(waves)==15 and np.isfinite(waves).all()
pd.DataFrame(rows,columns=['trial','Hz','amplitude_mm','gain_s','phase_deg']).to_csv(out/'trial_frf.csv',index=False)
w=np.array(waves); time=t[show]
sel=(time>=blocks[0]['analysis_interval_s'][0])&(time<end)
pos=w[:,5,:][:,sel]
pd.DataFrame(dict(trial=range(11,26),mean_mm=pos.mean(1),median_mm=np.median(pos,1))).to_csv(out/'trial.csv',index=False)
u,y=np.moveaxis(np.array(coeff),-1,0)
rng=np.random.default_rng(1212)
def stats(a):
    return np.column_stack([a.mean(0),np.percentile(a,[50,5,95,2.5,97.5],axis=0).T])
cols=['mean','median','lo90','hi90','lo95','hi95']
freq=[b['frequency_hz'] for b in blocks]
records=[]
for n in range(1,16):
    weights=rng.multinomial(n,np.ones(15)/15,10000)/n
    h=(weights@(y*u.conj()))/(weights@abs(u)**2)
    for metric,data in [('amplitude_mm',50*abs(h)),('gain_s',abs(h)),('position_mm',weights@pos.mean(1)[:,None])]:
        for f,row in zip(freq if metric!='position_mm' else [0],stats(data)):
            records.append([metric,n,f,*row])
df=pd.DataFrame(records,columns=['metric','n','Hz',*cols])
df.to_csv(out/'bootstrap.csv',index=False)
print(df[(df.n==15)&(df.metric!='gain_s')].round(3).to_string(index=False),flush=True)
fig,axes=plt.subplots(3,2,figsize=(12,9.6),layout='constrained')
for ax,f in zip(axes.flat,[0,*freq]):
    d=df[(df.Hz==f)&(df.metric!='gain_s')]
    ax.axhline(0,color='#bbb',lw=.7)
    ax.vlines(d.n,d.lo95,d.hi95,color='#123c6d',label='95% CI')
    ax.vlines(d.n,d.lo90,d.hi90,color='#74bdb0',lw=6,label='90% CI')
    ax.scatter(d.n,d['mean'],color='#123c6d',s=20,label='平均',zorder=4)
    ax.scatter(d.n,d['median'],marker='_',color='#bc641c',s=120,label='中央値',zorder=5)
    ax.set(title=f'{f:g} Hz   |   目標重心の片振幅' if f else '刺激区間の目標重心の平均位置',xticks=range(1,16),ylabel='片振幅 [mm]' if f else '平均位置 [mm]',xlabel='抽出試行数',xlim=(.3,15.7))
    ax.set_axisbelow(True)
    ax.grid(alpha=.25)
    ax.title.set_fontsize(10)
    if f: ax.set(ylim=(0,2.6),yticks=np.arange(0,2.6,.5))
axes.flat[0].legend(ncol=2,fontsize=8,loc='upper right')

fig.savefig(out/'intervals.png',dpi=180)
for ax in axes.flat[1:]:
    ax.yaxis.set_major_locator(plt.MaxNLocator(6))
    ax.autoscale(axis='y')
    ax.set_ylim(bottom=0)
fig.savefig(out/'intervals_detail.png',dpi=180)
plt.close(fig)
names=['視覚変位\nmm','視覚速度\nmm/s','COP変位\nmm','COP速度\nmm/s','推定重心\nmm','目標重心\nmm']
for j in range(-1,15):
    fig,axes=plt.subplots(6,1,sharex=True,figsize=(16,10))
    fig.subplots_adjust(hspace=.18,top=.91,bottom=.07,left=.08,right=.98)
    for l,ax in enumerate(axes):
        for k,b in enumerate(blocks):
            a,e=b['analysis_interval_s']
            ax.axvspan(a,e,color='#e8f3f7' if k%2==0 else '#faf3e6')
            if l==0: ax.text((a+e)/2,1.04,f"{freq[k]} Hz",transform=ax.get_xaxis_transform(),ha='center')
        if j<0: ax.plot(time,w[:,l].T,color='#839aaa',lw=.45,alpha=.4)
        ax.plot(time,w[:,l].mean(0) if j<0 else w[j,l],color='#bd4722' if l==5 else '#004564',lw=1)
        ax.set(ylabel=names[l],xlim=(-8,129),xticks=np.arange(0,130,10))
        ax.grid(alpha=.22)
    axes[-1].set_xlabel('刺激開始からの時間 [s]')
    fig.suptitle('前後方向   /   '+('011–025   淡線は各試行、濃線は平均' if j<0 else f'試行 {11+j:03}')+'      |      COP  5 Hz LPF',fontsize=15)
    fig.savefig(out/('waves.png' if j<0 else f'wave_{11+j:03}.png'),dpi=125)
    plt.close(fig)
# Pointwise uncertainty of the 15-trial mean
s=np.vstack([stats(weights@a.T) for a in np.array_split(w[:,5].T,100)])
d=pd.DataFrame(s,columns=cols)
d.insert(0,'time_s',time)
d['observed_mean']=w[:,5].mean(0)
d['observed_median']=np.median(w[:,5],axis=0)
d.to_csv(out/'pointwise_mm.csv',index=False,float_format='%.7g')
fig,ax=plt.subplots(figsize=(16,4),layout='constrained')
for q,color in [(95,'#cadeef'),(90,'#88becd')]:
    ax.fill_between(time,d[f'lo{q}'].values,d[f'hi{q}'].values,color=color,label=f'{q}% CI')
ax.plot(time,d.observed_mean,color='#153559',label='平均')
ax.plot(time,d.observed_median,color='#ba4317',lw=.9,label='中央値')
ax.set(xlim=(-8,129),xlabel='時間 [s]',ylabel='目標重心変位 [mm]',title='15試行の目標重心位置と各時点の平均の信頼区間')
ax.legend(ncol=4)
fig.savefig(out/'pointwise.png',dpi=150)

# Trial-ensemble H1 and magnitude-squared coherence
from analyze import h1
fig,axes=plt.subplots(3,1,figsize=(6,8.8),sharex=False,layout='constrained')

groups=[]
for label,ix,color,marker in [('011–025',slice(None),'#123c6d','o'),('011–015',slice(5),'#bc641c','^'),('016–020',slice(5,10),'#1a806e','s'),('021–025',slice(10,None),'#895cab','D')]:
    h,coh=h1(u[ix],y[ix])
    assert np.all((coh>=0)&(coh<=1))
    full=not groups
    if full:
        ref_h=h
        phase0=np.rad2deg(np.unwrap(np.angle(h)))
    phase=phase0+np.angle(h/ref_h,deg=True)
    groups.append(pd.DataFrame(dict(trials=label,Hz=freq,gain_s=abs(h),phase_deg=phase,coherence=coh)))
    for ax,val in zip(axes,[abs(h),phase,coh]):
        ax.plot(freq,val,color=color,marker=marker,label={'011–025':'全15試行','011–015':'前半5試行','016–020':'中盤5試行','021–025':'後半5試行'}[label],
                lw=1.2,ls='none' if ax is axes[1] else '-')
for ax,name in zip(axes,['ゲイン [s]','位相 [deg]','試行間コヒーレンス']):
    ax.set(ylabel=name,xticks=freq,xlim=(.075,.525))
    ax.grid(alpha=.25)

axes[0].legend(fontsize=8,loc='upper right')
axes[2].set(ylim=(-.035,1.035),xlabel='提示周波数 [Hz]')
fig.savefig(out/'bode.png',dpi=180)
pd.concat(groups).to_csv(out/'bode.csv',index=False,encoding='utf-8-sig')
print(groups[0].iloc[:,1:].round(4))



