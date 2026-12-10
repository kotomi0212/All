from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.signal import butter, sosfiltfilt
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research_sync/analysis_tools'))
from correct_head_gravity import compensate,displacement,G
SOURCE=ROOT/'research_sync/recordings/saved'
OUT=ROOT/'2611/1210_sinweep_raw';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Meiryo','font.size':9,'svg.fonttype':'none'})
def savefig(fig,path,**kwargs):
    fig.savefig(path,**kwargs)
    # Keep colorbars vector as well as the signal curves.
    from matplotlib.collections import QuadMesh
    for ax in fig.axes:
        for artist in ax.collections:
            if isinstance(artist,QuadMesh):artist.set_rasterized(False)
    fig.savefig(path.with_suffix('.svg'))
labels=['刺激変位 [mm]','刺激速度 [mm/s]','COP AP変位 [mm]','COP AP速度 [mm/s]','推定COM AP変位 [mm]','推定COM AP速度 [mm/s]','頭部 AP推定変位 [mm]\n重力補正・帯域制限あり']
cols=['stimulus_mm','stimulus_velocity_mm_s','cop_ap_mm','cop_ap_velocity_mm_s','com_ap_mm','com_ap_velocity_mm_s','head_estimate_mm']
records=[];audit=[];windows=[]
for folder in sorted(SOURCE.glob('20261210_*_ap_stepped_sine_*')):
    n=folder.name;m=json.loads((folder/f'{n}_metadata.json').read_text(encoding='utf-8-sig'))
    subject=m['participant']['subject']
    if subject not in ['kamiya','otsubo']:continue
    assert m['termination']=='complete'
    q=pd.read_csv(folder/f'{n}_quest.csv');b=pd.read_csv(folder/f'{n}_combalance.csv');p=m['device_parameters'];s=m['stimulus']
    qt=q.pc_mapped_time_s.to_numpy();qe=q.stimulus_elapsed_s.to_numpy();ft=b.pc_estimated_sample_time_s.to_numpy()
    assert all(np.all(np.diff(x)>0) for x in [qt,qe,ft])
    slope,offset=np.polyfit(qt-qt[0],qe,1);bt=(ft-qt[0])*slope+offset
    z=-float(p['FpAz0']);mass=m['weight_estimate']['body_mass_kg'];h=m['participant']['height_cm']/100
    mb=.978*mass;lb=.513*h;jb=.0473*mass*h*h
    cop=(b.sensor_Mx_Nm-z*b.sensor_Fy_N).to_numpy()/b.sensor_Fz_N.to_numpy()*1000
    ml=(-b.sensor_My_Nm+z*b.sensor_Fx_N).to_numpy()/b.sensor_Fz_N.to_numpy()*1000
    com=(b.sensor_Mx_Nm-(z+jb/(mb*lb)+.039*h+lb)*b.sensor_Fy_N).to_numpy()/(mb*G)*1000
    cv=np.gradient(cop,bt);vv=np.gradient(com,bt)
    force_fs=1/np.median(np.diff(bt))
    assert np.max(np.abs(np.diff(bt)*force_fs-1))<.01
    sos=butter(4,3.,fs=force_fs,output='sos')
    # Filter full pre/post-stimulus acquisition before cropping, then differentiate.
    cop_lp=sosfiltfilt(sos,cop);com_lp=sosfiltfilt(sos,com)
    cop_vlp=np.gradient(cop_lp,bt);com_vlp=np.gradient(com_lp,bt)
    # Uniform full record for existing 6-axis head reconstruction only.
    fs=1/np.median(np.diff(ft));ut=ft[0]+np.arange(int((ft[-1]-ft[0])*fs)+1)/fs
    et=(ut-qt[0])*slope+offset;pre=(et>=-2)&(et<0);assert pre.sum()>=100
    raw=np.column_stack([np.interp(ut,ft,b[f'external_imu_count_{i}']) for i in range(6)])
    ar=['G2','G4','G8','G16'].index(p['AccelRange']);gr=['D250','D500','D1000','D2000'].index(p['GyroRange'])
    def param(k,idx):return np.array(p[k]['values']).reshape(2,3,4)[1,:,idx]
    assert np.allclose(np.array(p['AccelItf']['values']).reshape(2,4,3,3)[1,ar],np.eye(3))
    assert np.allclose(np.array(p['GyroItf']['values']).reshape(2,4,3,3)[1,gr],np.eye(3))
    acc=(raw[:,:3]-param('AccelZero',ar))*param('AccelPrf',ar)*G
    gyro=np.deg2rad((raw[:,3:]-param('GyroZero',gr))*param('GyroPrf',gr))
    a,tilt,bias=compensate(acc,gyro,1/fs,pre,30.)
    head=displacement(a,fs);head-=np.mean(head[pre])
    keep=(bt>=0)&(bt<=s['duration_s'])&(bt>=qe[0])&(bt<=qe[-1]);t=bt[keep]
    d=pd.DataFrame(dict(time_s=t,stimulus_mm=np.interp(t,qe,q.ap_displacement_m)*1000,stimulus_velocity_mm_s=np.interp(t,qe,q.ap_velocity_m_s)*1000,cop_ap_mm=cop[keep],cop_ml_mm=ml[keep],cop_ap_velocity_mm_s=cv[keep],com_ap_mm=com[keep],com_ap_velocity_mm_s=vv[keep],head_estimate_mm=np.interp(t,et,head),head_corrected_acceleration_m_s2=np.interp(t,et,a),head_raw_z_counts=b.external_imu_count_2.to_numpy()[keep]))
    d['cop_ap_lp3_mm']=cop_lp[keep];d['com_ap_lp3_mm']=com_lp[keep]
    d['cop_ap_velocity_lp3_mm_s']=cop_vlp[keep];d['com_ap_velocity_lp3_mm_s']=com_vlp[keep]
    assert np.isfinite(d.to_numpy()).all() and b.sensor_Fz_N.min()>20
    d.to_csv(OUT/f'{n}.csv',index=False)
    title=f"{subject} | {s['velocity_amplitude_m_s']*100:g} cm/s | {s['direction']}"
    records.append((subject,title,n,d,s))
    audit.append(dict(trial=n,source=str(folder),sex_assumption='male',height_m=h,mass_kg=mass,n=len(d),max_force_gap_s=float(np.diff(bt).max()),max_quest_gap_s=float(np.diff(qe).max()),clock_residual_max_s=float(abs((qt-qt[0])*slope+offset-qe).max()),initial_accel_norm_g=float(np.linalg.norm(acc[pre].mean(axis=0))/G),gyro_bias_deg_s=np.rad2deg(bias).tolist()))
    print(title,flush=True)

def wave(axs,rec):
    subject,title,n,d,s=rec
    for i,(ax,col,lab) in enumerate(zip(axs,cols,labels)):
        ax.plot(d.time_s,d[col],lw=.55,color=['#666666','#666666','#156fa6','#156fa6','#ba5024','#ba5024','#268052'][i])
        for block in s['frequency_blocks']:
            lo,hi=block['analysis_interval_s'];ax.axvspan(lo,hi,alpha=.065,color='steelblue')
            if i==0:ax.text((lo+hi)/2,1.01,f"{block['frequency_hz']:g} Hz",transform=ax.get_xaxis_transform(),ha='center',fontsize=8)
        ax.set(ylabel=lab,xlim=(0,s['duration_s']));ax.grid(alpha=.2)
    axs[0].set_title(title,pad=24);axs[-1].set_xlabel('刺激開始からの時間 [s]')
for rec in records:
    fig,axs=plt.subplots(7,1,figsize=(15,15),sharex=True,layout='constrained');wave(axs,rec)
    savefig(fig,OUT/f'{rec[2]}_raw.png',dpi=130);plt.close(fig)
for subject in ['kamiya','otsubo']:
    rr=[r for r in records if r[0]==subject]
    fig,axs=plt.subplots(7,4,figsize=(26,16),layout='constrained')
    for j,r in enumerate(rr):wave(axs[:,j],r)
    fig.suptitle(f'{subject} — SinWEEP 2026-12-10 | 平滑化なし（頭部推定のみ補正あり）',fontsize=16)
    savefig(fig,OUT/f'{subject}_raw_overview.png',dpi=130);plt.close(fig)
    fig,axs=plt.subplots(4,5,figsize=(20,16),layout='constrained')
    for row,r in enumerate(rr):
        _,title,n,d,s=r
        for col,bl in enumerate(sorted(s['frequency_blocks'],key=lambda x:x['frequency_hz'])):
            f=bl['frequency_hz'];lo,hi=bl['analysis_interval_s'];lo=hi-4/f
            k=(d.time_s>=lo)&(d.time_s<hi);v=d[k];assert len(v)>4/f*95
            windows.append(dict(trial=n,frequency_hz=f,start_s=lo,end_s=hi,cycles=4,n=len(v)))
            v.to_csv(OUT/f'{n}_cop_{f:g}Hz_last4.csv',index=False)
            ax=axs[row,col];xy=v[['cop_ml_mm','cop_ap_mm']].to_numpy();phase=(v.time_s.to_numpy()-lo)*f
            lc=LineCollection(np.stack([xy[:-1],xy[1:]],axis=1),cmap='viridis',norm=plt.Normalize(0,4),linewidths=.7);lc.set_array(phase[:-1]);ax.add_collection(lc)
            center=(xy.min(axis=0)+xy.max(axis=0))/2;half=max(np.ptp(xy,axis=0).max()*.55,1)
            ax.set(xlim=(center[0]-half,center[0]+half),ylim=(center[1]-half,center[1]+half),aspect='equal',xlabel='COP ML [mm]',ylabel='COP AP [mm]',title=f'{title}\n{f:g} Hz | {lo:.2f}–{hi:.2f} s')
            ax.scatter(*xy[0],s=18,c='orange',marker='o');ax.scatter(*xy[-1],s=22,c='red',marker='x');ax.grid(alpha=.2)
    fig.colorbar(lc,ax=axs.ravel().tolist(),label='切り出し開始からの周期数（橙○：開始、赤×：終了）',shrink=.6)
    fig.suptitle(f'{subject} — 各周波数の後半4周期 COP軌跡 | 無平滑化・平均除去なし・縦横同縮尺（パネルごとに範囲調整）',fontsize=14)
    savefig(fig,OUT/f'{subject}_cop_last4.png',dpi=150);plt.close(fig)
# Additional seven-channel figures with low-pass displacement and derived velocity.
raw_cols=cols.copy();raw_labels=labels.copy()
cols=['stimulus_mm','stimulus_velocity_mm_s','cop_ap_lp3_mm','cop_ap_velocity_lp3_mm_s','com_ap_lp3_mm','com_ap_velocity_lp3_mm_s','head_estimate_mm']
labels=['刺激変位 [mm]','刺激速度 [mm/s]','COP AP変位 [mm]\n3 Hz LP','COP AP速度 [mm/s]\n3 Hz LP変位の微分','推定COM AP変位 [mm]\n3 Hz LP','推定COM AP速度 [mm/s]\n3 Hz LP変位の微分',raw_labels[-1]]
for rec in records:
    fig,axs=plt.subplots(7,1,figsize=(15,15),sharex=True,layout='constrained');wave(axs,rec)
    savefig(fig,OUT/f'{rec[2]}_lp3.png',dpi=130);plt.close(fig)
for subject in ['kamiya','otsubo']:
    rr=[r for r in records if r[0]==subject]
    fig,axs=plt.subplots(7,4,figsize=(26,16),layout='constrained')
    for j,r in enumerate(rr):wave(axs[:,j],r)
    fig.suptitle(f'{subject} — COP・COM変位に3 Hz 4次Butterworthゼロ位相LP → 数値微分',fontsize=16)
    savefig(fig,OUT/f'{subject}_lp3_overview.png',dpi=130);plt.close(fig)
    fig,axs=plt.subplots(4,2,figsize=(17,12),layout='constrained')
    for row,r in enumerate(rr):
        _,title,_,d,st=r
        for col,prefix in enumerate(['cop','com']):
            ax=axs[row,col]
            ax.plot(d.time_s,d[f'{prefix}_ap_velocity_mm_s'],color='#b6b6b6',lw=.45,label='無平滑化の微分')
            ax.plot(d.time_s,d[f'{prefix}_ap_velocity_lp3_mm_s'],color='#156fa6' if col==0 else '#ba5024',lw=.8,label='変位3 Hz LP → 微分')
            ax.set(title=title+' | '+prefix.upper(),ylabel='AP速度 [mm/s]',xlabel='時間 [s]',xlim=(0,st['duration_s']));ax.grid(alpha=.2)
            if row==0:ax.legend(fontsize=8)
    savefig(fig,OUT/f'{subject}_velocity_comparison.png',dpi=130);plt.close(fig)

pd.DataFrame(windows).to_csv(OUT/'cop_windows.csv',index=False)
method='''12月10日のkamiya・otsubo、各4試行（5/10 cm/s × up/down）。刺激はQuest記録値。COPは接触面原点補正：AP=(Mx-z Fy)/Fz、ML=(-My+z Fx)/Fz、z=-FpAz0。COMは既存の男性係数モデル：mb=.978m, lb=.513h, Jb=.0473mh²、AP=[Mx-(z+Jb/(mb lb)+.039h+lb)Fy]/(mb g)。COP/COMは絶対位置を保持、フィルタ・平均除去なし。速度は元の床反力サンプル時刻に対する中央差分（端点片側差分）、平滑化なし。生速度は高周波ノイズを強く含みうる。QuestのPC時刻と刺激時刻の線形対応で同期し、刺激のみ床反力時刻へ補間。遅延の任意補正なし。頭部は既存correct_head_gravityの6軸補正(tau=30 s)、刺激前2秒の静止を仮定、初期sensor Zの水平投影をAPとする。加速度を線形detrend、反射延長、0.05–4 Hzの周波数領域二重積分、1 Hz 4次ゼロ位相LP、刺激前2秒平均を基準。頭部変位は帯域制限した暫定推定で生計測変位ではない。頭部軸とプレートAPの解剖学的符号一致は未検証。COP軌跡は各analysis_interval_sの末尾4/f秒。各パネルの縦横は同縮尺、パネル間の表示範囲は異なる。'''
method+=' 追加LP版：COP/COM変位の全収録区間（刺激前後を含む）に3 Hz 4次Butterworthをsosfiltfiltで往復適用し、時刻に対する数値微分後に刺激区間を切り出す。4次は片方向次数、往復で振幅応答は二乗になる。元の生波形も保持。SVGは文字をテキスト、波形・COP線分をベクターで保存。'
(OUT/'method.json').write_text(json.dumps(dict(method=method,audit=audit),ensure_ascii=False,indent=2),encoding='utf-8')
html='<meta charset="utf-8"><title>SinWEEP 生波形・COP軌跡</title><style>body{font:16px/1.7 sans-serif;margin:30px}img{width:100%}p{max-width:1200px}</style><h1>SinWEEP 生波形・COP軌跡 2026-12-10</h1><p>'+method+'</p>'
for subject in ['kamiya','otsubo']:
    html+=f'<h2>{subject}：3 Hz LP後の波形</h2><a href="{subject}_lp3_overview.svg">ベクターSVG</a><img src="{subject}_lp3_overview.png"><h2>速度の比較</h2><a href="{subject}_velocity_comparison.svg">比較図SVG</a><img src="{subject}_velocity_comparison.png"><p><a href="{subject}_raw_overview.svg">生波形SVG</a> / <a href="{subject}_cop_last4.svg">COP軌跡SVG</a></p>'
    html+=f'<h2>{subject}：生波形</h2><a href="{subject}_raw_overview.png"><img src="{subject}_raw_overview.png"></a><h2>{subject}：周波数別COP軌跡</h2><img src="{subject}_cop_last4.png">'
    for r in [r for r in records if r[0]==subject]:html+=f'<h3>{r[1]}</h3><a href="{r[2]}.csv">全時系列CSV</a><img src="{r[2]}_raw.png">'
(OUT/'index.html').write_text(html,encoding='utf-8')
assert len(records)==8 and len(windows)==40
print('Validated 8 trials, 40 four-cycle windows. Output:',OUT)

