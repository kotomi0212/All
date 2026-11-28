from pathlib import Path
import json
import numpy as np
import pandas as pd
import pywt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;O=R/'wavelet_input_velocity';O.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Meiryo','font.size':10})
paths=sorted((R/'raw_timeseries').glob('*_stimulus.csv'),key=lambda p:int(p.name.split('_')[-2]))
assert len(paths)==12
freq=np.linspace(.02,1,240);dt=1/90
wavelet='cmor1.5-1.0';scales=pywt.frequency2scale(wavelet,freq*dt)
fig,axes=plt.subplots(6,2,figsize=(16,21),layout='constrained')
audit=[]
for i,p in enumerate(paths):
    stem=p.stem.removesuffix('_stimulus')
    source=R.parents[1]/'research_sync/recordings/saved'/stem/(stem+'_quest.csv')
    q=pd.read_csv(source)
    t=np.arange(9000)*dt;t=t[(t>=q.stimulus_elapsed_s.min())&(t<=q.stimulus_elapsed_s.max())]
    x=np.interp(t,q.stimulus_elapsed_s,q.ap_velocity_m_s)*1000
    x=x-x.mean()
    c,f=pywt.cwt(x,scales,wavelet,sampling_period=dt,method='fft')
    power=abs(c)**2;relative=power/power.max()
    assert np.isfinite(relative).all()
    np.savez_compressed(O/f'{stem}_cwt.npz',time_s=t,frequency_hz=f,power=power,relative_power=relative)
    title=stem.replace('20261128_seguchi_100s_sweep_','')
    ax=axes.flat[i]
    mesh=ax.pcolormesh(t[::9],f,relative[:,::9],shading='auto',cmap='magma',vmin=0,vmax=1,rasterized=True)
    ax.set(title=title,xlabel='時間 t [s]',ylabel='周波数 f [Hz]',xlim=(0,100),ylim=(.02,1))
    ax.axvline(10,color='white',ls=':',lw=.6,alpha=.6);ax.axvline(95,color='white',ls=':',lw=.6,alpha=.6)
    fig.colorbar(mesh,ax=ax,label='相対パワー',shrink=.8)
    single,aa=plt.subplots(figsize=(12,5),layout='constrained')
    mm=aa.pcolormesh(t[::9],f,relative[:,::9],shading='auto',cmap='magma',vmin=0,vmax=1,rasterized=True)
    aa.set(title=title+'：入力刺激速度のウェーブレットパワー',xlabel='時間 t [s]',ylabel='周波数 f [Hz]',xlim=(0,100),ylim=(.02,1))
    aa.axvline(10,color='white',ls=':',lw=.7);aa.axvline(95,color='white',ls=':',lw=.7)
    single.colorbar(mm,ax=aa,label='相対パワー |W|² / 試行内最大値')
    single.savefig(O/f'{stem}_cwt.png',dpi=160);plt.close(single)
    audit.append(dict(trial=stem,n=len(t),power_max=float(power.max())))
fig.suptitle('入力スイープ速度のみ：連続ウェーブレット変換（複素Morlet）\n色：各試行の最大値を1としたパワー |W|² ／ 白点線：10秒・95秒',fontsize=15)
fig.savefig(O/'all_12_input_wavelet.png',dpi=140);plt.close(fig)
(O/'method.json').write_text(json.dumps(dict(signal='Logged stimulus velocity in mm/s (ap_velocity_m_s from original Quest CSV, not numerical differentiation), no response signals',wavelet=wavelet,library='PyWavelets '+pywt.__version__,time='0-100 s, observed samples only, interpolate to 90 Hz; subtract whole-record mean',frequency='0.02-1 Hz, 240 linearly spaced frequencies; display grid does not imply resolution',power='abs(CWT coefficient)^2; no scale correction; not PSD per Hz',color='Normalize power to maximum independently per trial; linear color 0-1; cannot compare absolute power across trials by color',boundaries='PyWavelets zero extension outside record. No edge masking; low-frequency coefficients near record ends affected by boundaries.',processing='No Hann taper, no filtering; CWT provides its own localized wavelet window',audit=audit),ensure_ascii=False,indent=2),encoding='utf-8')
links=''.join(f'<h2>{p.stem.removesuffix("_stimulus")}</h2><img style="width:100%" src="{p.stem.removesuffix("_stimulus")}_cwt.png">' for p in paths)
(O/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>入力スイープ CWT</title><body style="max-width:1200px;margin:auto;font-family:sans-serif"><h1>入力スイープ速度のみのウェーブレットパワー</h1><p>横軸：時間、縦軸：周波数。色：各試行内で最大値1に正規化した |W|²。両端、特に低周波では端の影響あり。</p>'+links,encoding='utf-8')
print(O)
