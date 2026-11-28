from pathlib import Path
import json
import numpy as np
import pandas as pd
import pywt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;O=R/'wavelet_velocity_com';O.mkdir(exist_ok=True)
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
    x=np.interp(t,b.stimulus_elapsed_s,b.com_displacement_m)*1000;x-=x.mean()
    scales=pywt.frequency2scale(wavelet,f*dt)
    c,fc=pywt.cwt(x,scales,wavelet,sampling_period=dt,method='fft')
    assert np.allclose(f,fc)
    power=abs(c)**2;relative=power/power.max()
    assert np.isfinite(relative).all()
    np.savez_compressed(O/f'{stem}_com_cwt.npz',time_s=t,frequency_hz=f,power=power,relative_power=relative)
    single,aa=plt.subplots(1,2,figsize=(17,5),layout='constrained')
    title=stem.replace('20261128_seguchi_100s_sweep_','')
    for targets in (axes[i],aa):
        for ax,tt,pp,label in [(targets[0],tv,pv,'入力：刺激速度'),(targets[1],t,relative,'出力：COM推定変位')]:
            mesh=ax.pcolormesh(tt[::9],f,pp[:,::9],shading='auto',cmap='magma',vmin=0,vmax=1,rasterized=True)
            ax.set(title=label,xlabel='時間 t [s]',ylabel='周波数 f [Hz]',xlim=(0,100),ylim=(.02,1))
            for edge in [10,95]:ax.axvline(edge,color='white',ls=':',lw=.7,alpha=.7)
        targets[0].set_title(title+' ／ 入力：刺激速度')
    single.colorbar(mesh,ax=aa,label='各信号内の相対パワー |W|² / 最大値',shrink=.9)
    single.suptitle('複素Morletウェーブレット：刺激速度とCOM変位（別々に最大値1に正規化）')
    single.savefig(O/f'{stem}_velocity_com_cwt.png',dpi=150);plt.close(single)
    audit.append(dict(trial=stem,com_samples=len(t),com_power_max=float(power.max()),input_source=str(R/'wavelet_input_velocity'/f'{stem}_cwt.npz')))
fig.suptitle('左：刺激速度 ／ 右：COM推定変位\nウェーブレットパワー：各信号内の最大値を1に正規化（色の強さで絶対パワーは比較できません）',fontsize=15)
fig.colorbar(axes[0,0].collections[0],ax=axes.ravel().tolist(),label='相対パワー',shrink=.3)
fig.savefig(O/'all_12_velocity_com_wavelet.png',dpi=120);plt.close(fig)
(O/'method.json').write_text(json.dumps(dict(wavelet=wavelet,library='PyWavelets '+pywt.__version__,input='Reuse previous logged stimulus velocity CWT arrays without recalculation',output='COM displacement estimate from raw_timeseries CSV, in mm',time='0-100 s recorded overlap, common 90 Hz grid, linear interpolation, mean removal',frequency='0.02-1 Hz, same 240 frequencies as previous input velocity CWT',power='abs(CWT)^2; no scale correction, not PSD per Hz',normalization='Each signal and each trial separately normalized by maximum power',processing='No filtering, no Hann taper, no detrending beyond mean removal',boundary='Zero extension outside record; no edge masking, especially low frequencies affected near endpoints',display='Left input velocity, right COM displacement. Dotted vertical lines at 10 and 95 s.',audit=audit),ensure_ascii=False,indent=2),encoding='utf-8')
links=''.join(f'<h2>{p.name.removesuffix("_com_imu.csv")}</h2><img style="width:100%" src="{p.name.removesuffix("_com_imu.csv")}_velocity_com_cwt.png">' for p in paths)
(O/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>刺激速度とCOM変位 CWT</title><body style="max-width:1700px;margin:auto;font-family:sans-serif"><h1>左：刺激速度 ／ 右：COM推定変位</h1><p>各信号内の最大パワーを1に正規化。色で絶対パワーは比較できません。両端、特に低周波は端の影響を含みます。</p>'+links,encoding='utf-8')
print(O)
