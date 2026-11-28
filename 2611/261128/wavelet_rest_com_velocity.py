from pathlib import Path
import json
import numpy as np
import pandas as pd
import pywt
from scipy.signal import butter,sosfiltfilt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
R=Path(__file__).resolve().parent;O=R/'wavelet_rest_com_velocity_hp0p02';O.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Meiryo','font.size':11})
paths=sorted((R/'raw_timeseries/rest').glob('*_com_imu.csv'),key=lambda p:int(p.name.split('_')[-3]))
assert len(paths)==3
freq=np.linspace(.02,1,240);dt=1/90;wavelet='cmor1.5-1.0'
scales=pywt.frequency2scale(wavelet,freq*dt)
fig,axs=plt.subplots(3,1,figsize=(14,13),layout='constrained');audit=[]
for i,p in enumerate(paths):
    stem=p.name.removesuffix('_com_imu.csv');b=pd.read_csv(p)
    full_t=np.arange(b.stimulus_elapsed_s.min(),b.stimulus_elapsed_s.max(),dt)
    raw=np.interp(full_t,b.stimulus_elapsed_s,b.com_displacement_m)*1000
    filtered=sosfiltfilt(butter(4,.02,btype='highpass',fs=90,output='sos'),raw,padlen=min(4500,len(raw)-1))
    v=np.gradient(filtered,dt,edge_order=2)
    pd.DataFrame({'stimulus_elapsed_s':full_t,'com_raw_mm':raw,'com_highpass_mm':filtered,'com_velocity_mm_s':v}).to_csv(O/f'{stem}_velocity.csv',index=False)
    t=np.arange(5400)*dt;t=t[(t>=full_t[0])&(t<=full_t[-1])]
    x=np.interp(t,full_t,v);x-=x.mean()
    c,f=pywt.cwt(x,scales,wavelet,sampling_period=dt,method='fft');power=abs(c)**2
    assert np.isfinite(power).all()
    np.savez_compressed(O/f'{stem}_cwt.npz',time_s=t,frequency_hz=f,power=power)
    mask=f<=.6;vmax=float(power[mask].max());norm=LogNorm(vmin=vmax*1e-4,vmax=vmax,clip=True)
    single,aa=plt.subplots(figsize=(13,5),layout='constrained')
    for ax,owner in [(axs[i],fig),(aa,single)]:
        mesh=ax.pcolormesh(t[::9],f[mask],power[mask,::9],shading='auto',cmap='magma',norm=norm,rasterized=True)
        ax.set(title=stem.replace('20261128_seguchi_60s_','')+'：静止立位 COM速度（HP 0.02 Hz）',xlabel='静止条件開始からの時間 t [s]',ylabel='周波数 f [Hz]',xlim=(0,60),ylim=(.02,.6))
        owner.colorbar(mesh,ax=ax,label='パワー |W|²（対数色表示）',shrink=.85)
    single.savefig(O/f'{stem}_cwt.png',dpi=150);plt.close(single)
    audit.append(dict(trial=stem,n=len(t),color_min=vmax*1e-4,color_max=vmax))
fig.suptitle('静止立位3試行：COM速度のウェーブレットパワー\nスイープ条件と同じ処理・対数色表示（カラーバーは試行ごとに独立）',fontsize=14)
fig.savefig(O/'all_3_rest_com_velocity_wavelet.png',dpi=150);plt.close(fig)
(O/'method.json').write_text(json.dumps(dict(signal='Estimated COM velocity in mm/s; no stimulus input or FRF',processing='COM displacement resampled to 90 Hz, order-4 Butterworth HP 0.02 Hz applied forward/backward with odd reflection padding min(4500,N-1); differentiate with numpy.gradient edge_order=2; crop 0-60 s, mean removal',wavelet=wavelet,frequency='Same 240 frequencies 0.02-1 Hz as sweep; display 0.02-0.6 Hz',power='abs(CWT)^2, no scale correction',color='Independent LogNorm per trial, displayed power maximum*1e-4 to maximum, no maximum normalization',boundary='Filter and CWT boundary effects remain, especially low frequency near endpoints; 60 s records shorter than sweep records',audit=audit),ensure_ascii=False,indent=2),encoding='utf-8')
(O/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>静止立位COM速度 CWT</title><body style="max-width:1400px;margin:auto;font-family:sans-serif"><h1>静止立位3試行：COM速度</h1><p>HP 0.02 Hz後に時間微分。パワーは対数色表示、各試行独立のカラーバー。記録両端の低周波には処理の影響が残ります。</p><img style="width:100%" src="all_3_rest_com_velocity_wavelet.png">',encoding='utf-8')
print(O)
