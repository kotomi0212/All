from pathlib import Path
import json
import numpy as np
import pandas as pd
import pywt
from scipy.signal import butter, sosfiltfilt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;O=R/'wavelet_velocity_com_velocity_hp0p02';O.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Meiryo','font.size':10})
paths=sorted((R/'raw_timeseries').glob('*_com_imu.csv'),key=lambda p:int(p.name.split('_')[-3]))
assert len(paths)==12
wavelet='cmor1.5-1.0';dt=1/90
fig,axes=plt.subplots(12,2,figsize=(17,35),layout='constrained')
audit=[]
for i,p in enumerate(paths):
    stem=p.name.removesuffix('_com_imu.csv');b=pd.read_csv(p)
    velocity=np.load(R/'wavelet_input_velocity'/f'{stem}_cwt.npz')
    tv=velocity['time_s'];f=velocity['frequency_hz'];pv=velocity['relative_power']
    t=tv[(tv>=b.stimulus_elapsed_s.min())&(tv<=b.stimulus_elapsed_s.max())]
    full_t=np.arange(b.stimulus_elapsed_s.min(),b.stimulus_elapsed_s.max(),dt)
    raw=np.interp(full_t,b.stimulus_elapsed_s,b.com_displacement_m)*1000
    sos=butter(4,.02,btype='highpass',fs=90,output='sos')
    filtered=sosfiltfilt(sos,raw,padlen=min(4500,len(raw)-1))
    com_velocity=np.gradient(filtered,dt,edge_order=2)
    assert np.isfinite(com_velocity).all()
    x=np.interp(t,full_t,com_velocity);x-=x.mean()
    pd.DataFrame({'stimulus_elapsed_s':full_t,'com_raw_mm':raw,'com_highpass_mm':filtered,'com_velocity_mm_s':com_velocity}).to_csv(O/f'{stem}_filtered_com.csv',index=False)
    scales=pywt.frequency2scale(wavelet,f*dt)
    c,fc=pywt.cwt(x,scales,wavelet,sampling_period=dt,method='fft')
    assert np.allclose(f,fc)
    power=abs(c)**2;relative=power/power.max()
    assert np.isfinite(relative).all()
    np.savez_compressed(O/f'{stem}_com_cwt.npz',time_s=t,frequency_hz=f,power=power,relative_power=relative)
    single,aa=plt.subplots(1,2,figsize=(17,5),layout='constrained')
    title=stem.replace('20261128_seguchi_100s_sweep_','')
    for targets in (axes[i],aa):
        for ax,tt,pp,label in [(targets[0],tv,pv,'入力：刺激速度'),(targets[1],t,relative,'出力：COM速度（HP 0.02 Hz）')]:
            mesh=ax.pcolormesh(tt[::9],f[f<=.6],pp[f<=.6,::9],shading='auto',cmap='magma',vmin=0,vmax=1,rasterized=True)
            ax.set(title=label,xlabel='時間 t [s]',ylabel='周波数 f [Hz]',xlim=(0,100),ylim=(.02,.6))
            for edge in [10,95]:ax.axvline(edge,color='white',ls=':',lw=.7,alpha=.7)
        targets[0].set_title(title+' ／ 入力：刺激速度')
    single.colorbar(mesh,ax=aa,label='各信号内の相対パワー |W|² / 最大値',shrink=.9)
    single.suptitle('複素Morletウェーブレット：刺激速度とCOM速度 HP 0.02 Hz（別々に最大値1に正規化）')
    single.savefig(O/f'{stem}_velocity_com_cwt.png',dpi=150);plt.close(single)
    audit.append(dict(trial=stem,com_samples=len(t),com_power_max=float(power.max()),input_source=str(R/'wavelet_input_velocity'/f'{stem}_cwt.npz')))
fig.suptitle('左：刺激速度 ／ 右：COM速度（HP 0.02 Hz）\nウェーブレットパワー：各信号内の最大値を1に正規化（色の強さで絶対パワーは比較できません）',fontsize=15)
fig.colorbar(axes[0,0].collections[0],ax=axes.ravel().tolist(),label='相対パワー',shrink=.3)
fig.savefig(O/'all_12_velocity_com_wavelet.png',dpi=120);plt.close(fig)
(O/'method.json').write_text(json.dumps(dict(wavelet=wavelet,library='PyWavelets '+pywt.__version__,input='Reuse previous logged stimulus velocity CWT arrays without recalculation',output='COM velocity in mm/s: numerical derivative of highpass-filtered COM displacement',time='0-100 s recorded overlap, common 90 Hz grid, linear interpolation, mean removal',frequency='CWT computed on same 0.02-1 Hz grid as input; display limited to 0.02-0.6 Hz',power='abs(CWT)^2; no scale correction, not PSD per Hz',normalization='Each signal and each trial separately normalized by maximum power',processing='COM only: order-4 Butterworth highpass 0.02 Hz, forward-backward sosfiltfilt (effective order 8), odd reflection padding 50 s or N-1, Full available displacement record filtered, then differentiated using numpy.gradient(dt=1/90, edge_order=2), central differences internally. Crop to 0-100 s after differentiation. Input velocity unfiltered. Mean removal after filtering, no Hann taper',boundary='Zero extension outside record; no edge masking, especially low frequencies affected near endpoints',display='Left input velocity, right COM velocity. Dotted vertical lines at 10 and 95 s.',audit=audit),ensure_ascii=False,indent=2),encoding='utf-8')
links=''.join(f'<h2>{p.name.removesuffix("_com_imu.csv")}</h2><img style="width:100%" src="{p.name.removesuffix("_com_imu.csv")}_velocity_com_cwt.png">' for p in paths)
(O/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>刺激速度とCOM速度 CWT</title><body style="max-width:1700px;margin:auto;font-family:sans-serif"><h1>左：刺激速度 ／ 右：COM速度（HP 0.02 Hz）</h1><p>各信号内の最大パワーを1に正規化。色で絶対パワーは比較できません。両端、特に低周波は端の影響を含みます。</p>'+links,encoding='utf-8')
print(O)
