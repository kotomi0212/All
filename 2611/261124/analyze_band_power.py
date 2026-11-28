"""FFT band powers of pre-regression head acceleration and estimated COM position."""
from pathlib import Path
from dataclasses import asdict
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from band_power import Config,common_runs,uniform_window,periodogram,bands,sine_validation
from trial_signals import load_trial

DEFAULT_OUT=Path(__file__).resolve().parents[1]/'1130/band_power'
SUBJECTS=['seguchi','otsubo','takato']
NAMES=dict(seguchi='瀬口',otsubo='大坪',takato='たかと')
SIGNALS=dict(head_acceleration=('頭部加速度','(m/s^2)^2/Hz','(m/s^2)^2','m/s^2'),
             com_displacement=('COM推定変位','m^2/Hz','m^2','m'))

def analyze_trial(trial,config,out,start=30.,end=90.):
    out.mkdir(parents=True,exist_ok=True)
    # The raw sensor timeline is checked as well: the existing IMU preprocessing
    # resamples to a uniform grid, which alone cannot prove absence of raw gaps.
    source_series=list(trial['signals'].values())+[(trial['raw_elapsed_s'],np.ones(len(trial['raw_elapsed_s'])))]
    core=trial['core_interval_s']
    runs=common_runs(source_series,core,config.gap_factor)
    if not any(a<=start+1e-8 and b>=end-1e-8 for a,b in runs):
        raise ValueError(f"{trial['trial']}: main window is not continuously covered inside the stimulus core")
    windows=[(f'main_{end-start:g}s',start,end)]
    if runs:
        a,b=max(runs,key=lambda r:r[1]-r[0])
        # Quantize inwards onto the configured uniform sampling grid.
        a=np.ceil((a-1e-8)*config.sampling_hz)/config.sampling_hz
        b=np.floor((b+1e-8)*config.sampling_hz)/config.sampling_hz
        if b-a>end-start+1/config.sampling_hz:
            windows.append((f'longer_{b-a:g}s',float(a),float(b)))
    all_rows=[];summaries=[]
    for label,a,b in windows:
        folder=out/trial['trial']/label;folder.mkdir(parents=True,exist_ok=True)
        fig,axes=plt.subplots(2,3,figsize=(16,8),layout='constrained')
        series_csv={};metadata={}
        for row,(key,(t,y)) in enumerate(trial['signals'].items()):
            grid,values,sampling=uniform_window(t,y,a,b,config.sampling_hz,config.gap_factor)
            freq,psd,detrended,info=periodogram(values,config.sampling_hz,config.zero_padding_factor)
            signal_title,psd_unit,power_unit,rms_unit=SIGNALS[key]
            info.update(sampling)
            resolution_note='0.01-Hz bins are aggregation intervals, not independent resolved frequencies; resolution depends on T and Hann window. Zero padding only refines the integration grid.'
            records=bands(freq,psd,config)
            for r in records:
                r.update(trial=trial['trial'],subject=trial['subject'],signal=key,window_label=label,
                    band_width_hz=config.band_width_hz,band_rms=float(np.sqrt(r['band_power'])),
                    psd_unit=psd_unit,band_power_unit=power_unit,band_rms_unit=rms_unit,
                    analysis_start_s=a,analysis_end_s=b,sampling_hz=config.sampling_hz,
                    duration_s=info['duration_s'],samples=info['samples'],n_fft=info['n_fft'],
                    unpadded_df_hz=info['unpadded_df_hz'],fft_df_hz=info['fft_df_hz'],
                    zero_padding_factor=config.zero_padding_factor,hann_enbw_hz=info['hann_enbw_hz'],
                    source_sampling_hz=info['source_sampling_hz'],source_max_step_s=info['source_max_step_s'],
                    resolution_note=resolution_note.replace('0.01-Hz',f'{config.band_width_hz:g}-Hz'))
            pd.DataFrame(records).to_csv(folder/f'{key}_bands.csv',index=False)
            np.savetxt(folder/f'{key}_psd.csv',np.c_[freq,psd],delimiter=',',
                       header=f'frequency_hz,psd [{psd_unit}]',comments='')
            series_csv.update(time_s=grid,**{key:values,key+'_detrended':detrended})
            metadata[key]=dict(**info,psd_unit=psd_unit,band_power_unit=power_unit,band_rms_unit=rms_unit)
            all_rows.extend(records)
            summaries.append(dict(trial=trial['trial'],signal=key,window_label=label,start_s=a,end_s=b,
                **info,band_power_sum=float(sum(r['band_power'] for r in records))))
            full,zoom,bar=axes[row]
            full.loglog(freq[1:],np.maximum(psd[1:],np.finfo(float).tiny),color='#0072B2',lw=.8)
            full.set(title=signal_title+' 全PSD',xlabel='周波数 [Hz]',ylabel=f'PSD [{psd_unit}]')
            edge=config.center_max_hz+config.band_width_hz/2
            keep=freq<=edge+info['fft_df_hz']
            zoom.plot(freq[keep],psd[keep],color='#0072B2',lw=1)
            zoom.set(title='PSD 評価帯域の拡大',xlim=(0,edge),xlabel='周波数 [Hz]',ylabel=f'PSD [{psd_unit}]')
            bar.bar([r['band_center_hz'] for r in records],[r['band_power'] for r in records],
                    width=config.band_width_hz*.9,color='#D55E00',align='center')
            bar.set(title=f'{config.band_width_hz:g} Hz幅の帯域パワー',xlim=(0,edge),
                    xlabel='帯域中心周波数 [Hz]',ylabel=f'帯域パワー [{power_unit}]')
            for ax in axes[row]:ax.grid(alpha=.2)
        pd.DataFrame(series_csv).to_csv(folder/'time_series_before_regression.csv',index=False)
        (folder/'metadata.json').write_text(json.dumps(dict(trial=trial['trial'],window_label=label,
            analysis_interval_s=[a,b],signals=metadata,band_config=asdict(config),
            integration='piecewise-linear trapezoidal integral with interpolated exact lower/upper band boundaries',
            same_stimulus_core_s=core,continuous_common_intervals_s=runs),ensure_ascii=False,indent=2),encoding='utf-8')
        T=b-a
        fig.suptitle(f"{NAMES.get(trial['subject'],trial['subject'])} | {a:g}–{b:g}秒（{T:g}秒）| 回帰前の時系列・平均と線形トレンドのみ除去\n"
            f"Hann窓・片側PSD・窓パワー補正 | 1/T={1/T:.5f} Hz、FFT表示間隔={metadata['head_acceleration']['fft_df_hz']:.6f} Hz\n"
            f"{config.band_width_hz:g} Hz幅は集計幅：独立な周波数分解能ではない（Hann ENBW={1.5/T:.5f} Hz）| 入力による除算なし",fontsize=12)
        fig.savefig(folder/'psd_and_band_power.png',dpi=150);plt.close(fig)
        print(f"Saved {trial['subject']} {label}: {a:g}-{b:g} s, {len(records)} bands per signal",flush=True)
    return all_rows,summaries

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--subjects',nargs='+',default=SUBJECTS)
    parser.add_argument('--config',type=Path,help='JSON fields matching band_power.Config')
    parser.add_argument('--start',type=float,default=30);parser.add_argument('--end',type=float,default=90)
    args=parser.parse_args()
    config=Config(**(json.loads(args.config.read_text(encoding='utf-8-sig')) if args.config else {}))
    config.centers()
    plt.rcParams.update({'font.family':'Yu Gothic','font.size':9,'axes.unicode_minus':False})
    args.output.mkdir(parents=True,exist_ok=True)
    validation=sine_validation(padding_factor=config.zero_padding_factor)
    if validation['relative_error']>.002 or validation['parseval_relative_error']>1e-10:
        raise AssertionError(f'PSD normalization check failed: {validation}')
    (args.output/'sine_validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    (args.output/'config.json').write_text(json.dumps(asdict(config),indent=2),encoding='utf-8')
    all_rows=[];summaries=[];sources=[]
    for subject in args.subjects:
        trial=load_trial(subject)
        for kind,p in trial['paths'].items():
            sources.append(dict(trial=trial['trial'],kind=kind,path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        rows,info=analyze_trial(trial,config,args.output,args.start,args.end)
        all_rows.extend(rows);summaries.extend(info)
    pd.DataFrame(all_rows).to_csv(args.output/'all_band_powers.csv',index=False)
    pd.DataFrame(summaries).to_csv(args.output/'window_summary.csv',index=False)
    (args.output/'source_audit.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(validation,indent=2))

if __name__=='__main__':main()
