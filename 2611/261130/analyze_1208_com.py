"""December 8 stepped sine: blockwise harmonic response, no historical trials."""
from pathlib import Path
from html import escape
import json
import numpy as np
import pandas as pd
from scipy.signal import periodogram
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_grid_ap_com import SOURCE, read_signals

OUT=Path(__file__).resolve().parents[1]/'1208_com_response'
plt.rcParams.update({'font.family':'Meiryo','font.size':10})

def fit(t,x,y,f):
    tt=t-t.mean();phase=2*np.pi*f*tt
    base=np.column_stack([np.ones(len(t)),tt])
    d=np.column_stack([base,np.cos(phase),np.sin(phase)])
    samples=np.column_stack([x,y]);c=np.linalg.lstsq(d,samples,rcond=None)[0]
    residual=samples-d@c;b=np.linalg.lstsq(base,samples,rcond=None)[0]
    r2=1-np.sum(residual**2,axis=0)/np.sum((samples-base@b)**2,axis=0)
    z=c[2]-1j*c[3]
    return z,z[1]/z[0],r2,c[1]

def main():
    OUT.mkdir(exist_ok=True);rows=[];cyrows=[];spectra=[];manifest=[]
    # Validate gain and phase convention including an independent linear drift.
    t=np.arange(5000)/100;x=np.cos(2*np.pi*.1*t);y=2*np.cos(2*np.pi*.1*t+np.pi/6)+.02*t
    _,h,_,_=fit(t,x,y,.1)
    assert np.allclose([abs(h),np.angle(h)],[2,np.pi/6],atol=1e-9)
    for folder in sorted(SOURCE.glob('20261208_*stepped_sine*')):
        m=json.loads((folder/f'{folder.name}_metadata.json').read_text(encoding='utf-8-sig'))
        assert m['termination']=='complete';st=m['stimulus'];assert st['waveform']=='ap_position_stepped_sine'
        ct,com,qt,_,disp,_,_=read_signals(folder,m)
        assert np.max(np.diff(ct))<.1 and np.max(np.diff(qt))<.1
        t=np.arange(np.ceil(max(0,ct.min(),qt.min())*100),np.floor(min(st['duration_s'],ct.max(),qt.max())*100)+1)/100
        u=np.interp(t,qt,disp);y=np.interp(t,ct,com)
        pd.DataFrame(dict(time_s=t,input_displacement_m=u,estimated_com_m=y)).to_csv(OUT/f'{folder.name}_timeseries.csv',index=False)
        trialrows=[]
        for block in st['frequency_blocks']:
            f=block['frequency_hz'];lo,hi=block['analysis_interval_s'];amps=[]
            for cycle in range(5):
                a=lo+cycle/f;b=min(hi,lo+(cycle+1)/f);k=(t>=a)&(t<b)
                # Global phase reference, common to all cycles.
                tc=t[k]-lo;ph=2*np.pi*f*tc
                d=np.column_stack([np.ones(k.sum()),np.cos(ph),np.sin(ph)])
                c=np.linalg.lstsq(d,np.column_stack([u[k],y[k]]),rcond=None)[0]
                amp=c[1]-1j*c[2];amps.append(amp)
                cyrows.append(dict(trial=folder.name,frequency_hz=f,cycle=cycle+1,input_real=amp[0].real,input_imag=amp[0].imag,output_real=amp[1].real,output_imag=amp[1].imag))
            amps=np.asarray(amps)
            for skip in (0,1):
                k=(t>=lo+skip/f)&(t<hi);assert k.sum()>100
                z,h,r2,slope=fit(t[k],u[k],y[k],f)
                aa=amps[skip:];coh=abs(np.vdot(aa[:,0],aa[:,1]))**2/(np.vdot(aa[:,0],aa[:,0]).real*np.vdot(aa[:,1],aa[:,1]).real)
                r=dict(trial=folder.name,subject=m['participant']['subject'],direction=st['direction'],frequency_hz=f,skip_cycles=skip,cycles=5-skip,n=k.sum(),input_amplitude_m=abs(z[0]),designed_input_amplitude_m=block['displacement_amplitude_m'],com_amplitude_mm=1000*abs(z[1]),gain_m_m=abs(h),phase_deg=np.angle(h,deg=True),cycle_coherence=coh,input_partial_r2=r2[0],com_partial_r2=r2[1],com_trend_mm_s=slope[1]*1000,H_real=h.real,H_imag=h.imag)
                rows.append(r);trialrows.append(r)
            k=(t>=lo)&(t<hi)
            fp,px=periodogram(u[k],100,window='hann');_,py=periodogram(y[k],100,window='hann')
            spectra.extend(dict(trial=folder.name,block_frequency_hz=f,frequency_hz=ff,input_psd_m2_Hz=xx,com_psd_m2_Hz=yy) for ff,xx,yy in zip(fp,px,py))
        df=pd.DataFrame(trialrows)
        fig,axs=plt.subplots(3,2,figsize=(12,10),layout='constrained')
        axs[0,0].plot(t,u*1000,label='刺激');axs[0,0].plot(t,(y-y.mean())*1000,label='推定COM（平均差）');axs[0,0].set(xlabel='時間 [s]',ylabel='変位 [mm]');axs[0,0].legend()
        for bl in st['frequency_blocks']:
            a,b=bl['analysis_interval_s'];axs[0,0].axvspan(a,b,alpha=.07,color='green')
        fp,px=periodogram(u,100,window='hann');_,py=periodogram(y,100,window='hann')
        axs[0,1].semilogy(fp,px,label='刺激');axs[0,1].semilogy(fp,py,label='COM');axs[0,1].set(xlim=(.02,1),xlabel='周波数 [Hz]',ylabel='全試行PSD [m²/Hz]（記述用）');axs[0,1].legend()
        for skip,label in ((0,'全5周期'),(1,'先頭1周期除外：4周期')):
            z=df[df.skip_cycles==skip].sort_values('frequency_hz')
            for ax,col in zip((axs[1,0],axs[1,1],axs[2,0],axs[2,1]),('gain_m_m','phase_deg','cycle_coherence','com_partial_r2')):
                ax.plot(z.frequency_hz,z[col],marker='o',ls='none' if col=='phase_deg' else '-',label=label)
        for ax,lab in zip((axs[1,0],axs[1,1],axs[2,0],axs[2,1]),('ゲイン [m/m]','位相 [deg]','周期間コヒーレンス（参考）','COM刺激成分 partial R²')):
            ax.set(xlabel='提示周波数 [Hz]',ylabel=lab,xticks=np.arange(.1,.8,.1));ax.legend(fontsize=8)
        axs[1,1].set_ylim(-190,190);axs[2,0].set_ylim(-.03,1.03);axs[2,1].set_ylim(-.03,1.03)
        for ax in axs.flat:ax.grid(alpha=.25)
        fig.suptitle(folder.name+'\n刺激変位 → 推定COM変位／周波数別解析、遅延補正なし')
        fig.savefig(OUT/f'{folder.name}.png',dpi=140);plt.close(fig)
        manifest.append(dict(trial=folder.name,metadata=str(folder/f'{folder.name}_metadata.json'),quest_clock=m['quest_clock'],timing_validation=m['timing_validation'],body_mass=m['weight_estimate'],force_clock=m.get('force_sample_clock_estimate')))
    result=pd.DataFrame(rows);assert result.trial.nunique()==8 and len(result)==112
    assert result.cycle_coherence.between(0,1+1e-12).all()
    result.to_csv(OUT/'frequency_response.csv',index=False);pd.DataFrame(cyrows).to_csv(OUT/'cycle_amplitudes.csv',index=False);pd.DataFrame(spectra).to_csv(OUT/'block_psd.csv',index=False)
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    report(result)
    print(result[result.skip_cycles==1][['subject','direction','frequency_hz','gain_m_m','phase_deg','cycle_coherence','com_partial_r2']].to_string(index=False))
    print('Validated: gain 2, phase +30 degrees with drift; 8 trials x 7 frequencies x 2 windows. Output:',OUT)

def report(df):
    intro='''<h1>12月8日：段階正弦波による推定COM応答</h1><p>12月8日の4名×上り下り＝8試行のみを使用。0.1–0.7 Hz、各5周期、加速度振幅0.06 m/s²一定。11月データは使用していない。振幅依存性・反復再現性・共振確定は今回評価しない。</p>
<h2>入出力と方法</h2><p>入力：Questのap_displacement_m [m]。出力：床反力・モーメント由来の推定COM変位 [m]。既存式 x={Mx−[−FpAz0+Jb/(mb lb)+0.039h+lb]Fy}/(mb g)、mb=.978m、lb=.513h、Jb=.0473mh²。直接計測したCOMではなく、身体モデル・校正・推定体重に依存する。COPのみからの変換ではない。既存コードの式とAP符号を維持。</p><p>QuestのPCマッピング時刻→刺激経過時刻の直線対応で床反力サンプル時刻を変換。範囲内で共通100 Hzに線形補間。フィルタや任意の遅延補正なし。絶対的な表示・センサ取得遅延は未校正で、位相から生理的遅延を確定しない。AP正方向の一致は校正動作で確認が必要。</p><p>メタデータの周波数別analysis_interval_sを使用。各周波数で定数＋一次トレンド＋sin/cosを同時に最小二乗推定し、出力/入力の複素振幅比からゲイン・位相を計算。5周期全部と先頭1周期除外の4周期を比較。1周期除外だけで定常状態を保証しない。</p><p>コヒーレンスは同一周波数の各周期の複素振幅を、定数＋sin/cosで求めて平均した指標。4または5周期のみで過大評価されうる。独立試行による信頼区間や因果性の証明ではない。周期ごとのフィットには一次トレンドを含めていないためドリフトの影響にも注意。partial R²はトレンドのみのモデルからの残差減少率で、同じデータへの当てはめを表す。指標を併用し、単独閾値で採否を決めない。</p><p>PSDはHann periodogram。全試行PSDは切り替えを含む記述図、周波数ブロック別PSDはblock_psd.csvに保存。ゲイン等はブロックごとに推定し、全試行を一括で定常FRFとして扱わない。</p>
<h2>結果の読む順序</h2><table><tr><th>確認</th><th>次の判断</th></tr><tr><td>5周期と4周期のゲイン・位相</td><td>大きな差がある周波数は切り替え直後の過渡やドリフトの影響を疑う。次回はその周波数の周期数や整定時間を増やす。</td></tr><tr><td>周期間整合性とpartial R²</td><td>両方が相対的に高く、窓変更でも結果が保たれる領域から形状を読む。低い領域を即「応答なし」としない。</td></tr><tr><td>入力・COMの振幅</td><td>加速度振幅一定なので変位振幅は約152 mm（0.1 Hz）から3.10 mm（0.7 Hz）へ低下。高周波の低整合性があれば入力変位の小ささも候補。周波数と変位振幅の効果は分離できず、振幅依存性は評価しない。</td></tr><tr><td>ゲインの山と位相</td><td>7周波数のみで共振や折れ点を確定しない。安定して見える変化の周辺を次回細かく測る候補にする。</td></tr><tr><td>上り・下り</td><td>別々に表示。順序・順応・過渡が異なるため反復再現性と同一視しない。違いがあればまず周期ごとの変化を見る。</td></tr><tr><td>時定数・遅延</td><td>低周波平坦部や仮モデル、同期・符号の裏付けが不足する場合は数値化しない。フィッシャー情報最適化はその後。</td></tr></table>
<p><a href="frequency_response.csv">全数値CSV</a> / <a href="cycle_amplitudes.csv">周期別振幅CSV</a> / <a href="block_psd.csv">ブロック別PSD</a> / <a href="manifest.json">入力元・同期情報</a></p>'''
    body=intro
    for name,z in df.groupby('trial',sort=True):
        cols=['frequency_hz','skip_cycles','input_amplitude_m','com_amplitude_mm','gain_m_m','phase_deg','cycle_coherence','com_partial_r2']
        body+=f'<h2>{escape(name)}</h2><img src="{escape(name)}.png">'+z[cols].to_html(index=False,float_format=lambda x:f'{x:.4g}')
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>1208 COM応答</title><style>body{font:16px/1.65 sans-serif;max-width:1250px;margin:30px auto;padding:0 20px;color:#253849}img{width:100%}table{border-collapse:collapse;display:block;overflow:auto}td,th{border:1px solid #cbd5df;padding:8px}th{background:#eef3f6}</style>'+body,encoding='utf-8')

if __name__=='__main__':main()
