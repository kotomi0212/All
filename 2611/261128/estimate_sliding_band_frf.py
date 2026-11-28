"""Sliding 0.01 Hz band-integrated FRF per trial."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
O=R/'band_frf_0p01Hz';O.mkdir(exist_ok=True)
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
    centers=np.arange(1,100)*.01
    centers=centers[(centers-.005>=lo-1e-12)&(centers+.005<=hi+1e-12)]
    assert len(centers)>0
    for col,output,unit in [('com_displacement_m','COM','m/m'),('imu_z_acceleration_m_s2','head_Z','(m/s^2)/m')]:
        y=np.interp(grid,b.stimulus_elapsed_s,b[col]);Y=np.fft.rfft((y-y.mean())*w)
        sxy=np.conj(X)*Y*norm
        for center in centers:
            low,high=center-.005,center+.005
            denom=integrate(f,sxx,low,high)
            assert denom>0
            cross=integrate(f,sxy,low,high);H=cross/denom
            rows.append(dict(trial=stem,trial_number=int(stem.rsplit('_',1)[1]),band=st['band'],direction=st['direction'],output=output,frequency_hz=center,band_low_hz=low,band_high_hz=high,gain=abs(H),gain_unit=unit,phase_deg=np.angle(H,deg=True),H_real=H.real,H_imag=H.imag,input_band_power_m2=denom,n=len(grid),sample_start_s=grid[0],sample_end_s=grid[-1],fft_spacing_hz=100/len(grid)))
df=pd.DataFrame(rows)
assert df.groupby(['trial','output']).ngroups==24
assert np.isfinite(df[['gain','phase_deg']]).all().all()
df.to_csv(O/'frequency_response.csv',index=False,encoding='utf-8-sig')
plt.rcParams.update({'font.family':'Meiryo','font.size':9})
trials=df.trial.drop_duplicates().tolist()
fig,axs=plt.subplots(12,4,figsize=(22,29),layout='constrained')
for r,trial in enumerate(trials):
    block=df[df.trial==trial]
    for k,out in enumerate(['COM','head_Z']):
        d=block[block.output==out].sort_values('frequency_hz')
        for j,col in enumerate(['gain','phase_deg']):
            ax=axs[r,k*2+j]
            ff=d.frequency_hz.to_numpy();vv=d[col].to_numpy()
            if col=='phase_deg':
                cuts=np.where(abs(np.diff(vv))>180)[0]+1
                ff=np.insert(ff,cuts,np.nan);vv=np.insert(vv,cuts,np.nan)
            ax.plot(ff,vv,'o-',ms=2.5,lw=.8,color='tab:orange' if k==0 else 'tab:green')
            ax.grid(alpha=.25)
            band=int(d.band.iloc[0]);lims=[(.05,.1077217345015942),(.1077217345015942,.23207944168063893),(.23207944168063893,.5)][band-1]
            ax.set_xlim(*lims)
            if j:ax.set_ylim(-180,180);ax.set_yticks([-180,-90,0,90,180])
            else:ax.set_ylim(bottom=0)
            ax.set_xlabel('周波数 [Hz]')
    axs[r,0].set_ylabel(trial.replace('20261128_seguchi_100s_sweep_','')+'\nゲイン [m/m]')
    axs[r,1].set_ylabel('位相 [deg]')
    axs[r,2].set_ylabel('ゲイン [(m/s²)/m]')
    axs[r,3].set_ylabel('位相 [deg]')
for ax,title in zip(axs[0],['刺激変位 → COM変位：ゲイン','刺激変位 → COM変位：位相','刺激変位 → 頭部Z加速度：ゲイン','刺激変位 → 頭部Z加速度：位相']):ax.set_title(title)
fig.savefig(O/'all_12_trials_frf.png',dpi=140)
plt.close(fig)
for trial in trials:
    df[df.trial==trial].to_csv(O/f'{trial}_frf.csv',index=False,encoding='utf-8-sig')
method=dict(band_full_width_hz=.01,center_step_hz=.01,center_grid='Multiples of 0.01 Hz; use only bands entirely inside each stimulus sweep range',interval='0-100 s; common observed range only',resampling='Linear interpolation to common 100 Hz grid without extrapolation',processing='Mean removal and Hann window, no filtering, no gravity compensation, no zero padding',spectra='Sxy=conj(X)*Y, Sxx=abs(X)^2. Integrate complex Sxy and real Sxx separately, then divide.',integration='Piecewise-linear interpolation of original FFT spectra at exact band boundaries and trapezoidal integration',phase='arg(H) in [-180,180] deg; negative means output lags stimulus. Lines broken across phase wrap.',head='External IMU Z acceleration, +Z=AP positive per user. Not converted to displacement.',note='Original FFT spacing approximately 0.01 Hz; Hann broadening remains. Band integration does not create independent finer resolution.',validation='Synthetic gain 2 / phase +30 deg convention check passed; 12 trials x 2 outputs, finite values verified.')
(O/'method.json').write_text(json.dumps(method,ensure_ascii=False,indent=2),encoding='utf-8')
print(df.groupby(['band','output']).size().to_string())
print(O)
