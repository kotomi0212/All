"""One band-integrated FRF estimate per sweep trial and output."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
O=R/'band_frf';O.mkdir(exist_ok=True)
S=R.parents[1]/'research_sync/recordings/saved'
rows=[]
def integrate(f,s,lo,hi):
    inside=(f>lo)&(f<hi)
    ff=np.r_[lo,f[inside],hi]
    ss=np.r_[np.interp(lo,f,s),s[inside],np.interp(hi,f,s)]
    return np.trapezoid(ss,ff)
# Convention sanity check: positive 30 deg output phase must give +30 deg.
t=np.arange(10000)/100
x=np.cos(2*np.pi*.2*t);y=2*np.cos(2*np.pi*.2*t+np.pi/6)
a=np.fft.rfft(x);b=np.fft.rfft(y)
h=np.conj(a[20])*b[20]/abs(a[20])**2
assert np.allclose([abs(h),np.angle(h)],[2,np.pi/6])
for p in sorted((R/'raw_timeseries').glob('*_com_imu.csv'),key=lambda p:int(p.name.split('_')[-3])):
    stem=p.name.removesuffix('_com_imu.csv')
    b=pd.read_csv(p);q=pd.read_csv(p.with_name(stem+'_stimulus.csv'))
    m=json.loads((S/stem/(stem+'_metadata.json')).read_text(encoding='utf-8-sig'))
    st=m['stimulus'];lo,hi=sorted([st['start_frequency_hz'],st['end_frequency_hz']])
    grid=np.arange(10000)/100
    grid=grid[(grid>=max(q.stimulus_elapsed_s.min(),b.stimulus_elapsed_s.min()))&(grid<=min(q.stimulus_elapsed_s.max(),b.stimulus_elapsed_s.max()))]
    x=np.interp(grid,q.stimulus_elapsed_s,q.stimulus_displacement_m)
    w=np.hanning(len(grid));X=np.fft.rfft((x-x.mean())*w)
    f=np.fft.rfftfreq(len(grid),.01)
    norm=2/(100*np.sum(w*w))
    sxx=abs(X)**2*norm
    denom=integrate(f,sxx,lo,hi)
    assert denom>0
    for col,output,unit in [('com_displacement_m','COM','m/m'),('imu_z_acceleration_m_s2','head_Z','(m/s^2)/m')]:
        y=np.interp(grid,b.stimulus_elapsed_s,b[col]);Y=np.fft.rfft((y-y.mean())*w)
        sxy=np.conj(X)*Y*norm
        cross=integrate(f,sxy,lo,hi);H=cross/denom
        rows.append(dict(trial=stem,trial_number=int(stem.rsplit('_',1)[1]),band=st['band'],direction=st['direction'],output=output,band_low_hz=lo,band_high_hz=hi,band_center_hz=(lo+hi)/2,gain=abs(H),gain_unit=unit,phase_deg=np.angle(H,deg=True),H_real=H.real,H_imag=H.imag,input_band_power_m2=denom,cross_band_real=cross.real,cross_band_imag=cross.imag,n=len(grid),sample_start_s=grid[0],sample_end_s=grid[-1],df_hz=100/len(grid)))
df=pd.DataFrame(rows);assert len(df)==24
df.to_csv(O/'band_frf.csv',index=False,encoding='utf-8-sig')
plt.rcParams.update({'font.family':'Meiryo','font.size':10})
fig,axs=plt.subplots(2,2,figsize=(15,9),layout='constrained')
for k,out in enumerate(['COM','head_Z']):
    d=df[df.output==out]
    labels=[f"{r.trial_number:03d}\nB{r.band} {'上り' if r.direction=='up' else '下り'}" for r in d.itertuples()]
    xx=np.arange(len(d))
    for j,col in enumerate(['gain','phase_deg']):
        ax=axs[j,k];ax.scatter(xx,d[col],color='tab:orange' if k==0 else 'tab:green');ax.set_xticks(xx,labels,fontsize=8);ax.grid(alpha=.25);ax.set_xlabel('試行番号・刺激帯域・方向')
        for xi,v in zip(xx,d[col]):ax.annotate(f'{v:.3g}',(xi,v),xytext=(0,6),textcoords='offset points',ha='center',fontsize=8)
    axs[0,k].set_title('刺激変位 → '+('COM変位' if k==0 else '頭部Z加速度（＋Z＝AP正）'))
    axs[0,k].set_ylabel('ゲイン ['+('m/m' if k==0 else '(m/s²)/m')+']');axs[0,k].set_ylim(bottom=0)
    axs[1,k].set_ylabel('位相 [deg]');axs[1,k].set_ylim(-180,180);axs[1,k].axhline(0,color='gray',lw=.7)
fig.suptitle('帯域積分FRF：各試行・各出力につき1点（0–100秒、平均除去、Hann窓）\nB1: 0.050–0.108 Hz / B2: 0.108–0.232 Hz / B3: 0.232–0.500 Hz')
fig.savefig(O/'band_frf.png',dpi=170);plt.close(fig)
(O/'method.json').write_text(json.dumps(dict(input='Logged stimulus displacement [m]',outputs=['COM displacement [m]','Head external IMU Z acceleration [m/s²]; +Z=AP positive per user'],interval='0-100 s, restricted to overlap of recorded samples',resampling='Linear interpolation to common 100 Hz grid, no extrapolation',processing='Subtract each signal mean; identical Hann window; no filters or gravity compensation',spectra='Sxy=conj(X)*Y; Sxx=conj(X)*X; one-sided density normalization',band_integration='Piecewise-linear interpolation at exact stimulus band edges, trapezoidal integration of complex Sxy and real Sxx separately; divide after integration',result='Gain=abs(H); phase=arg(H) in [-180,180] degrees. Negative phase means output lag with this convention.',note='No conversion of head acceleration to displacement; gain units differ between outputs. No averaging between trials.',validation='Synthetic sinusoid: gain 2 and output phase +30 deg recovered; 12 trials x 2 outputs verified.'),ensure_ascii=False,indent=2),encoding='utf-8')
print(df[['trial_number','output','gain','phase_deg']].to_string(index=False))
