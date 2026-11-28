from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'fft';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Meiryo','font.size':9})
audit=[]
def run(rest=False):
    source=ROOT/'raw_timeseries'/('rest' if rest else '')
    paths=sorted(source.glob('*_com_imu.csv'),key=lambda p:int(p.name.split('_')[-3]))
    n=len(paths);assert n==(3 if rest else 12)
    fig,axs=plt.subplots(n,3,figsize=(19,2.35*n),layout='constrained',squeeze=False)
    duration=60 if rest else 100
    for row,p in enumerate(paths):
        stem=p.name.removesuffix('_com_imu.csv'); b=pd.read_csv(p);q=pd.read_csv(source/f'{stem}_stimulus.csv')
        spec=[]
        for k,(frame,col,factor) in enumerate([(q,'stimulus_displacement_m',1000),(b,'com_displacement_m',1000),(b,'imu_z_acceleration_m_s2',1)]):
            t=frame.stimulus_elapsed_s.to_numpy();v=frame[col].to_numpy()*factor
            assert np.all(np.diff(t)>0)
            # Only interpolate inside observed data; avoid boundary extrapolation.
            fs=90. if k==0 else 100.
            grid=np.arange(int(duration*fs))/fs
            grid=grid[(grid>=t[0])&(grid<=t[-1])]
            x=np.interp(grid,t,v);x=x-x.mean()
            w=np.hanning(len(x));z=np.fft.rfft(x*w)
            amplitude=2*np.abs(z)/w.sum();amplitude[0]/=2
            if len(x)%2==0:amplitude[-1]/=2
            f=np.fft.rfftfreq(len(x),1/fs)
            spec.append(pd.DataFrame({'frequency_hz':f,'amplitude':amplitude}))
            ax=axs[row,k];ax.plot(f,amplitude,lw=.8,color=['tab:blue','tab:orange','tab:green'][k]);ax.set_xlim(0,1.0);ax.set_ylim(bottom=0);ax.grid(alpha=.25)
            ax.set_ylabel(('振幅 [mm]' if k<2 else '振幅 [m/s²]'))
            if k==0:ax.set_ylabel(stem.replace('20261128_seguchi_100s_sweep_','').replace('20261128_seguchi_60s_','')+'\n振幅 [mm]')
            label=['stimulus','com','head_z'][k]
            spec[-1].to_csv(OUT/f'{stem}_{label}_fft.csv',index=False)
            audit.append(dict(trial=stem,signal=label,n=len(x),fs_hz=fs,df_hz=fs/len(x),interval_s=[float(grid[0]),float(grid[-1])]))
    titles=['刺激変位 FFT','COM推定変位 FFT','頭部IMU加速度 Z（＋Z＝AP正）FFT']
    for ax,title in zip(axs[0],titles):ax.set_title(title)
    for ax in axs[-1]:ax.set_xlabel('周波数 [Hz]')
    tag='rest_3_trials' if rest else 'sweep_12_trials'
    fig.savefig(OUT/f'{tag}_fft.png',dpi=150)
    # Page-size excerpts preserve the identical row and column order.
    if not rest:
        for start in [0,6]:
            from matplotlib.transforms import Bbox
            fig.canvas.draw()
            boxes=[a.get_tightbbox(fig.canvas.get_renderer()) for a in axs[start:start+6].flat]
            box=Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted()).expanded(1.015,1.025)
            fig.savefig(OUT/f'sweep_fft_rows_{start+1}_{start+6}.png',dpi=150,bbox_inches=box)
    plt.close(fig)
run();run(True)
(OUT/'method.json').write_text(json.dumps(dict(method='Single-sided peak amplitude FFT; mean subtraction; Hann window; coherent gain correction; no zero padding; no filtering or gravity compensation.',interval='Sweep 0-100 s including onset/offset; rest 0-60 s. Only observed timestamps used.',resampling='Linear interpolation at 90 Hz for stimulus, 100 Hz for force/IMU. No extrapolation.',head='External IMU Z only, +Z = anatomical AP positive as specified by user.',display='Linear frequency 0-1.0 Hz; full spectra exported in CSV. Individual panel amplitude limits automatic.',note='Sweep spectra summarize the whole interval; not a frequency response or phase estimate.',audit=audit),ensure_ascii=False,indent=2),encoding='utf-8')
print(OUT)
