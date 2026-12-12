from pathlib import Path
import sys
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'1211_seguchi_repeats'))
from analyze_target_com import load,SOURCE,np,pd,plt,reconstruct,GRAVITY,DEFAULT_DELAY
t=np.arange(-1000,13000)/100
base=(t>=-8)&(t< -1)
signals=[]
for p in sorted(SOURCE.glob('20261212_seguchi_ap_stepped_sine_5cm_s_5cycles_up_*')):
    m,(ct,c,qt,v,x,*_)=load(p)
    mass=m['weight_estimate']['body_mass_kg']
    height=m['participant']['height_cm']/100
    mb,lb,jb=.978*mass,.513*height,.0473*mass*height**2
    y,dy=reconstruct(t,np.interp(t,ct,c),mb*GRAVITY/(jb/lb+mb*lb),DEFAULT_DELAY,orders=(0,1))
    signals.append([np.interp(t,qt,v,left=0),y-y[base].mean(),dy])
T=m['stimulus']['duration_s']
k=(t>=0)&(t<=T)
w=np.mean(signals,axis=0)*1000
assert len(signals)==15 and np.allclose(w[1,(t>=-8)&(t<129)],pd.read_csv(out/'pointwise_mm.csv').observed_mean)
x,y,dy=w[:,k]
t=t[k]
from scipy.signal import fftconvolve,resample_poly
import matplotlib.patheffects as pe
# Complex Morlet CWT with L1 scaling for local sinusoidal amplitude.
fs=10
data=resample_poly(np.stack([x,y])-np.mean([x,y],axis=1)[:,None],1,10,axis=1,padtype='line')
time=t[::10]
freq=np.arange(0.05,.801,.002)
A=np.empty((2,len(freq),len(time)))
for j,f in enumerate(freq):
    sigma=6/(2*np.pi*f)
    n=int(np.ceil(5*sigma*fs))
    tau=np.arange(-n,n+1)/fs
    env=np.exp(-.5*(tau/sigma)**2)
    kernel=2*env*(np.exp(2j*np.pi*f*tau)-np.exp(-18))/env.sum()
    A[:,j]=abs(fftconvolve(data,kernel[None,:],mode='same',axes=1))
ridge=freq[A[0].argmax(axis=0)]
blocks=m['stimulus']['frequency_blocks']
for b in blocks:
    a,e=b['analysis_interval_s']
    print(b['frequency_hz'],np.median(ridge[(time>=a)&(time<e)]))
print(A[1].max())
fig,ax=plt.subplots(figsize=(15,5.6))
fig.subplots_adjust(left=.065,right=.89,bottom=.16,top=.82)
im=ax.pcolormesh(time,freq,A[1],shading='auto',cmap='inferno',vmin=0)
cb=fig.colorbar(im,cax=fig.add_axes([.907,.16,.015,.66]))
cb.set_label('目標重心変位の局所振幅 [mm]',fontsize=11)
for b in blocks:
    a,e=b['analysis_interval_s']
    ax.axvline(a,color='white',alpha=.35,lw=.8,ls='--')
    ax.text((a+e)/2,1.025,f"{b['frequency_hz']} Hz",transform=ax.get_xaxis_transform(),ha='center',fontsize=11)
ax.axvline(e,color='white',alpha=.35,lw=.8,ls='--')
ax.plot(time,ridge,color='white',lw=2.1,path_effects=[pe.Stroke(linewidth=3.5,foreground='#18152b99'),pe.Normal()])
ax.set(xlim=(0,T),ylim=(.05,.8),xticks=np.arange(0,121,10),yticks=np.arange(.1,.81,.1),xlabel='刺激開始からの時間 [s]',ylabel='周波数 [Hz]')
fig.suptitle('目標重心変位の連続ウェーブレット変換　｜　白線：視覚刺激速度の卓越周波数',fontsize=16,y=.974)
fig.text(.065,.035,'011–025　15試行平均　／　複素Morlet　　破線は刺激区間の境界。両端付近は窓の影響を受けます。',color='#435365')
fig.savefig(out/'wavelet_overlay.png',dpi=200)
fig.savefig(out.parent.parent/'tmp/wavelet_preview.png',dpi=58)
np.savez_compressed(out/'wavelet.npz',time_s=time,frequency_hz=freq,visual_mm_s=A[0],target_mm=A[1],visual_ridge_hz=ridge)
