"""Trial-level spectra and phase consistency. Run after pilot.py."""
from pilot import SOURCE, HERE, TRIALS, load, target_signal, fit, np, pd, plt
from scipy.signal import detrend
out=HERE/'results'
t=np.arange(-800,8300)/100
use=(t>=0)&(t<75)
names=['visual','COM','target']+[f'imu{k}' for k in range(7)]
waves=[]; checks=[]
for number in TRIALS:
    folder,=SOURCE.glob(f'20261219_*0.2hz_15cycles_{number:03}')
    m,(ct,c,qt,v,*_)=load(folder)
    b=pd.read_csv(next(folder.glob('*combalance.csv')))
    raw=b[[f'external_imu_count_{k}' for k in range(7)]].values
    assert np.isfinite(raw).all() and np.all(np.diff(b.sample_index)==1)
    x=np.array([np.interp(t,qt,v,left=0),1000*np.interp(t,ct,c),1000*target_signal(m,t,ct,c),
                *[np.interp(t,ct,y) for y in raw.T]])[:,use]
    waves.append(x)
    checks.append(dict(trial=number,room=m['scene']['environment'],height=m['stimulus'].get('eye_height_m'),
        zeros=(raw==0).all(axis=1).sum(),imu_z_unique=len(np.unique(raw[:,2])),
        receipt_gap_ms=1000*np.diff(b.pc_after_block_read_s).max(),quest_gap_ms=1000*np.diff(qt).max(),
        velocity_error=np.max(abs(v[qt<75]-.2*np.sin(.4*np.pi*qt[qt<75])))))
pd.DataFrame(checks).to_csv(out/'quality.csv',index=False)
x=np.array(waves)
n=x.shape[-1]; f=np.fft.rfftfreq(n,.01)
z=2*np.fft.rfft(detrend(x,axis=-1),axis=-1)/n
z[:,:,[0,-1]]*=.5
a=abs(z)
# Exact sinusoid plus linear drift, relative to the logged velocity.
b=np.array([[fit(t[use],r[0],y,.2)[0][1] for y in r] for r in x])
phase=np.angle(b/b[:,0:1])
rng=np.random.default_rng(1219)
null=abs(np.exp(2j*np.pi*rng.random((200000,6))).mean(1))
rows=[];summary=[]
for j,name in enumerate(names):
    local=np.r_[9:15,16:22]
    ratios=a[:,j,15]/np.maximum(np.median(a[:,j,local],axis=1),1e-15)
    vec=np.exp(1j*phase[:,j]).mean()
    summary.append(dict(signal=name,mean_complex_amp=abs(b[:,j].mean()),median_amp=np.median(abs(b[:,j])),
        phase_deg=np.angle(b[:,j].mean()/b[:,0].mean(),deg=True),R=abs(vec),
        p_uniform=(1+(null>=abs(vec)).sum())/200001,median_ratio=np.median(ratios),above_neighbors=sum(ratios>1),
        local_max=sum(a[:,j,15]>=a[:,j,9:22].max(axis=1))))
    for i,k in enumerate(TRIALS):
        rows.append(dict(trial=k,signal=name,amplitude=abs(b[i,j]),phase_deg=np.degrees(phase[i,j]),
            fft_amp=a[i,j,15],ratio=ratios[i],peak_Hz=f[9+np.argmax(a[i,j,9:22])]))
pd.DataFrame(rows).to_csv(out/'by_trial.csv',index=False)
df=pd.DataFrame(summary);df.to_csv(out/'summary.csv',index=False)
print(df.iloc[[0,1,2,5]].round(5).to_string(index=False))
pd.DataFrame({'Hz':f,**{f'{name}_{k}':a[i,j] for i,k in enumerate(TRIALS) for j,name in enumerate(names)}}).to_csv(out/'fft.csv',index=False,float_format='%.8g')
fig,axes=plt.subplots(3,2,figsize=(11,8),gridspec_kw={'width_ratios':[1.65,1]},layout='constrained')
for (ax,ph),j,label in zip(axes,[5,1,2],['頭部IMU・Z [count]','推定重心 [mm]','目標重心（逆推定）[mm]']):
    ax.axvline(.2,color='#ce572a',ls='--',lw=1.3)
    sl=slice(6,39)
    ax.plot(f[sl],a[:,j,sl].T,color='#8da3b4',alpha=.55,lw=1)
    ax.plot(f[sl],a[:,j,sl].mean(0),color='#134c68',lw=2)
    ax.scatter(.2,a[:,j,15].mean(),color='#ce572a',zorder=4)
    ax.set(xlim=(.08,.5),ylim=(0,None),ylabel=label)
    ph.scatter(np.degrees(phase[:,j]),range(6),color='#134c68',s=34)
    ph.set(xlim=(-185,185),xticks=np.arange(-180,181,60),yticks=range(6),yticklabels=[f'{k:03}' for k in TRIALS],ylim=(5.6,-.6))
    ph.axvline(0,color='#888',lw=.7)
    for axis in (ax,ph):
        axis.grid(alpha=.18);axis.spines[['top','right']].set_visible(False)
axes[0,0].set_title('片側FFT振幅   ｜   細線は各試行、太線は振幅の平均')
axes[0,1].set_title('刺激速度に対する位相（0.2 Hz）')
axes[-1,0].set_xlabel('周波数 [Hz]');axes[-1,1].set_xlabel('位相 [度]   ±180°は同じ向き')
fig.suptitle('12/19    点群室  ｜  0.2 Hz・15周期 × 6試行',fontsize=16)
fig.savefig(out/'response.png',dpi=155)
segments=[]
for start,end in [(0,5),(5,10),(10,15),(5,15),(2,15),(0,15)]:
    sel=slice(start*500,end*500)
    for j in [5,1,2]:
        h=np.array([fit(t[use][sel],r[0,sel],r[j,sel],.2)[1] for r in x])
        R=abs(np.mean(np.exp(1j*np.angle(h))))
        segments.append(dict(first=start+1,last=end,signal=names[j],amplitude=.2*abs(h.mean()),
            phase=np.angle(h.mean(),deg=True),R=R,p_uniform=(1+sum(null>=R))/200001))
seg=pd.DataFrame(segments)
seg.to_csv(out/'segments.csv',index=False)
print(seg.round(3).to_string(index=False))
