"""Reproducible exploratory sweep diagnostics; no trial pooling or delay correction."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_grid_ap_com import SOURCE, read_signals
import plot_ap_com_sweep_response as local

OUT=Path(__file__).resolve().parents[1]/'1210_sinweep_com'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Meiryo','font.size':9})

def welch_response(x,y,n):
    kw=dict(fs=100,window='hann',nperseg=n,noverlap=n//2,detrend='constant')
    f,xx=signal.welch(x,**kw);_,yy=signal.welch(y,**kw)
    _,xy=signal.csd(x,y,**kw)
    h=xy/np.maximum(xx,1e-30)
    c=np.abs(xy)**2/np.maximum(xx*yy,1e-60)
    return f,xx,yy,h,np.clip(c,0,1)

def validate():
    t=np.arange(10000)/100
    rng=np.random.default_rng(1210)
    x=rng.normal(size=len(t)); y=2*x
    f,_,_,h,c=welch_response(x,y,4000)
    assert np.allclose(h,2) and np.allclose(c,1)
    st=dict(onset_s=10,sweep_s=85,start_frequency_hz=.23207944168,end_frequency_hz=.5)
    r=np.log(st['end_frequency_hz']/st['start_frequency_hz'])/85
    phase=2*np.pi*st['start_frequency_hz']*np.expm1(r*(t-10))/r
    x=np.cos(phase);y=2*np.cos(phase+np.pi/6)
    d=pd.DataFrame(dict(t_s=t,vr_ap_m_s=x,com_ap_velocity_m_s=y))
    z=local.estimate_response(d,st)
    assert np.allclose(z.gain,2,atol=1e-8)
    assert np.allclose(z.phase_deg,30,atol=1e-8)

def main():
    validate(); summaries=[];responses=[];manifest=[]
    for folder in sorted(SOURCE.iterdir()):
        if not folder.name.startswith(('20261128_','20261129_')):continue
        mp=folder/f'{folder.name}_metadata.json'
        if not mp.exists():continue
        m=json.loads(mp.read_text(encoding='utf-8-sig'));s=m['stimulus']
        if m['termination']!='complete' or s.get('waveform')!='ap_velocity_log_band_sweep':continue
        ct,cy,qt,v,x,_,_=read_signals(folder,m)
        lo,hi=s['analysis_interval_s'];a,b=sorted([s['start_frequency_hz'],s['end_frequency_hz']])
        t=np.arange(np.ceil(max(lo,ct.min(),qt.min())*100),np.floor(min(hi,ct.max(),qt.max())*100)+1)/100
        assert len(t)>4000 and np.max(np.diff(qt))<.1 and np.max(np.diff(ct))<.1
        u=np.interp(t,qt,x);y=np.interp(t,ct,cy)
        data=pd.DataFrame(dict(t_s=t,vr_ap_m_s=u,com_ap_velocity_m_s=y))
        pd.DataFrame(dict(time_s=t,stimulus_displacement_m=u,estimated_com_m=y)).to_csv(OUT/f'{folder.name}_timeseries.csv',index=False)
        tables=[]
        for cycles in (3,4,5):
            local.WINDOW_CYCLES=cycles
            z=local.estimate_response(data,s)
            if len(z):
                z=z.rename(columns={'stimulus_amplitude_m_s':'input_amplitude_m','com_velocity_amplitude_m_s':'output_amplitude_m','com_velocity_chirp_partial_r2':'output_partial_r2'})
                z=z.assign(trial=folder.name,window_cycles=cycles)
                tables.append(z);responses.append(z)
        local.WINDOW_CYCLES=4
        f,px,py,h,c=welch_response(u,y,4000)
        pd.DataFrame(dict(frequency_hz=f,input_psd_m2_Hz=px,com_psd_m2_Hz=py,H_real=h.real,H_imag=h.imag,gain_m_m=abs(h),phase_deg=np.angle(h,deg=True),welch_coherence=c)).to_csv(OUT/f'{folder.name}_welch.csv',index=False)
        fig,axs=plt.subplots(3,2,figsize=(12,10),layout='constrained')
        axs[0,0].plot(t,u*1000,label='刺激');axs[0,0].plot(t,(y-y.mean())*1000,label='推定COM（平均差）');axs[0,0].legend();axs[0,0].set(xlabel='時間 [s]',ylabel='変位 [mm]')
        fp,ppu=signal.periodogram(u,100,window='hann');_,ppy=signal.periodogram(y,100,window='hann')
        axs[0,1].semilogy(fp,ppu,label='刺激');axs[0,1].semilogy(fp,ppy,label='COM');axs[0,1].set(xlim=(.01,.65),ylabel='全区間PSD [m²/Hz]');axs[0,1].legend()
        keep=(f>=a)&(f<=b)
        for ax,val in zip((axs[1,0],axs[1,1],axs[2,0]),(abs(h),np.angle(h,deg=True),c)):
            ax.plot(f[keep],val[keep],'.--',color='gray',label='Welch 40秒')
        for z in tables:
            n=int(z.window_cycles.iloc[0]);style=dict(marker='o',ms=2,lw=1,label=f'局所 {n}周期')
            axs[1,0].plot(z.frequency_hz,z.gain,**style);axs[1,1].plot(z.frequency_hz,z.phase_deg,**style);axs[2,0].plot(z.frequency_hz,z.local_coherence,**style);axs[2,1].plot(z.frequency_hz,z.output_partial_r2,**style)
        for ax,label in zip((axs[1,0],axs[1,1],axs[2,0],axs[2,1]),('ゲイン [m/m]','位相 [deg]','コヒーレンス／局所整合性（参考）','COMの刺激位相成分 partial R²')):
            ax.set(xlim=(a,b),xlabel='周波数 [Hz]',ylabel=label);ax.legend(fontsize=7)
        axs[1,1].set_ylim(-190,190);axs[2,0].set_ylim(-.03,1.03);axs[2,1].set_ylim(-.03,1.03)
        for ax in axs.flat:ax.grid(alpha=.25)
        fig.suptitle(folder.name+'\n刺激変位 → 力・モーメント由来の推定COM変位（遅延補正なし）')
        fig.savefig(OUT/f'{folder.name}.png',dpi=130);plt.close(fig)
        z=next((z for z in tables if z.window_cycles.iloc[0]==4),None)
        r=dict(trial=folder.name,subject=m['participant']['subject'],band=s['band'],direction=s['direction'],frequency_low_hz=a,frequency_high_hz=b,total_cycles=s['start_frequency_hz']*np.expm1(np.log(s['end_frequency_hz']/s['start_frequency_hz']))/(np.log(s['end_frequency_hz']/s['start_frequency_hz'])/s['sweep_s']),n=len(t),com_sd_mm=np.std(y)*1000,welch_segments=1+(len(t)-4000)//2000,local_points=0 if z is None else len(z))
        if z is not None:r.update(local_frequency_min=z.frequency_hz.min(),local_frequency_max=z.frequency_hz.max(),gain_median=z.gain.median(),coherence_median=z.local_coherence.median(),partial_r2_median=z.output_partial_r2.median(),window_duration_max_s=(z.window_end_s-z.window_start_s).max())
        summaries.append(r);manifest.append(dict(trial=folder.name,metadata=str(mp),quest_clock=m.get('quest_clock'),timing_validation=m.get('timing_validation')))
    pd.DataFrame(summaries).to_csv(OUT/'summary.csv',index=False)
    pd.concat(responses,ignore_index=True).to_csv(OUT/'local_response.csv',index=False)
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(pd.DataFrame(summaries).to_string(index=False))
    print('Validation passed: Welch gain 2, chirp gain 2 and phase +30 degrees. Output:',OUT)

if __name__=='__main__':main()
