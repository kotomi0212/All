from pathlib import Path
import json,zipfile,xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy.signal import butter,sosfiltfilt,sosfreqz
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'2611/1210_sinweep_raw';OUT=BASE/'lp1_head_lp1';OUT.mkdir(exist_ok=True)
SOURCE=ROOT/'research_sync/recordings/saved'
SUBJECTS=('kamiya','otsubo','takato')
plt.rcParams.update({'font.family':'Meiryo','font.size':9,'svg.fonttype':'none'})
records=[];checks=[]
folders=sorted(folder for subject in SUBJECTS for folder in SOURCE.glob(f'20261210_{subject}_ap_stepped_sine_*'))
for folder in folders:
    n=folder.name;m=json.loads((folder/f'{n}_metadata.json').read_text(encoding='utf-8-sig'))
    q=pd.read_csv(folder/f'{n}_quest.csv');b=pd.read_csv(folder/f'{n}_combalance.csv');p=m['device_parameters'];s=m['stimulus']
    assert m['termination']=='complete' and s['waveform']=='ap_position_stepped_sine'
    qt=q.pc_mapped_time_s.to_numpy();qe=q.stimulus_elapsed_s.to_numpy();ft=b.pc_estimated_sample_time_s.to_numpy()
    assert all(np.all(np.diff(x)>0) for x in (qt,qe,ft))
    slope,off=np.polyfit(qt-qt[0],qe,1);bt=(ft-qt[0])*slope+off
    assert np.all(np.diff(bt)>0)
    fs=1/np.median(np.diff(bt));assert np.max(abs(np.diff(bt)*fs-1))<.01
    z=-float(p['FpAz0']);mass=m['weight_estimate']['body_mass_kg'];h=m['participant']['height_cm']/100
    mb=.978*mass;lb=.513*h;jb=.0473*mass*h*h
    cop=(b.sensor_Mx_Nm-z*b.sensor_Fy_N).to_numpy()/b.sensor_Fz_N.to_numpy()*1000
    com=(b.sensor_Mx_Nm-(z+jb/(mb*lb)+.039*h+lb)*b.sensor_Fy_N).to_numpy()/(mb*9.80665)*1000
    sos=butter(4,1.,fs=fs,output='sos')
    coplp=sosfiltfilt(sos,cop);comlp=sosfiltfilt(sos,com)
    keep=(bt>=0)&(bt<=s['duration_s'])&(bt>=qe[0])&(bt<=qe[-1]);t=bt[keep]
    ar=['G2','G4','G8','G16'].index(p['AccelRange'])
    assert np.allclose(np.array(p['AccelItf']['values']).reshape(2,4,3,3)[1,ar],np.eye(3))
    scale=np.array(p['AccelPrf']['values']).reshape(2,3,4)[1,2,ar]
    zero=np.array(p['AccelZero']['values']).reshape(2,3,4)[1,2,ar]
    head_counts=b.external_imu_count_2.to_numpy()
    assert np.ptp(head_counts[keep])>0
    head=(head_counts-zero)*scale*9.80665
    previous=BASE/f'{n}.csv'
    columns=['time_s','stimulus_mm','stimulus_velocity_mm_s','cop_ap_mm','com_ap_mm','cop_ap_velocity_mm_s','com_ap_velocity_mm_s']
    if previous.exists():
        d=pd.read_csv(previous,usecols=columns)[columns]
        np.testing.assert_allclose(t,d.time_s,atol=1e-8)
    else:
        d=pd.DataFrame(dict(
            time_s=t, stimulus_mm=np.interp(t,qe,q.ap_displacement_m)*1000,
            stimulus_velocity_mm_s=np.interp(t,qe,q.ap_velocity_m_s)*1000,
            cop_ap_mm=cop[keep], com_ap_mm=com[keep],
            cop_ap_velocity_mm_s=np.gradient(cop,bt)[keep],
            com_ap_velocity_mm_s=np.gradient(com,bt)[keep],
        ))
    for prefix,x in [('cop',coplp),('com',comlp)]:
        d[f'{prefix}_ap_lp1_mm']=x[keep];d[f'{prefix}_ap_velocity_lp1_mm_s']=np.gradient(x,bt)[keep]
    d['head_z_acceleration_lp1_m_s2']=sosfiltfilt(sos,head)[keep]
    d['head_raw_z_counts']=head_counts[keep];d['head_raw_z_acceleration_m_s2']=head[keep]
    assert np.isfinite(d.to_numpy()).all()
    d.to_csv(OUT/f'{n}_lp1_head_lp1.csv',index=False)
    subject=m['participant']['subject'];title=f"{subject} | {s['velocity_amplitude_m_s']*100:g} cm/s | {s['direction']}"
    records.append((subject,title,n,d,s))
    f,H=sosfreqz(sos,worN=[.1,.5,1.,2.],fs=fs)
    checks.append(dict(trial=n,fs_hz=fs,frequencies_hz=f.tolist(),forward_backward_amplitude=(abs(H)**2).tolist()))
cols=['stimulus_mm','stimulus_velocity_mm_s','cop_ap_lp1_mm','cop_ap_velocity_lp1_mm_s','com_ap_lp1_mm','com_ap_velocity_lp1_mm_s','head_z_acceleration_lp1_m_s2']
labels=['刺激変位 [mm]','刺激速度 [mm/s]','COP AP変位 [mm]\n1 Hz LP','COP AP速度 [mm/s]\nLP変位の微分','推定COM AP変位 [mm]\n1 Hz LP','推定COM AP速度 [mm/s]\nLP変位の微分','頭部Z加速度 [m/s²]\n1 Hz LP・重力補正なし']
colors=['#666666','#666666','#156fa6','#156fa6','#ba5024','#ba5024','#7546a0']
def draw(axs,r):
    _,title,_,d,s=r
    for i,(ax,col,lab) in enumerate(zip(axs,cols,labels)):
        ax.plot(d.time_s,d[col],color=colors[i],lw=.6)
        for bl in s['frequency_blocks']:
            lo,hi=bl['analysis_interval_s'];ax.axvspan(lo,hi,color='steelblue',alpha=.065)
            if i==0:ax.text((lo+hi)/2,1.01,f"{bl['frequency_hz']:g} Hz",transform=ax.get_xaxis_transform(),ha='center',fontsize=8)
        ax.set(ylabel=lab,xlim=(0,s['duration_s']));ax.grid(alpha=.2)
    axs[0].set_title(title,pad=24);axs[-1].set_xlabel('刺激開始からの時間 [s]')
def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=120);fig.savefig(OUT/f'{name}.svg');plt.close(fig)
for r in records:
    fig,axs=plt.subplots(7,1,figsize=(15,15),sharex=True,layout='constrained');draw(axs,r);save(fig,r[2]+'_lp1_head_lp1')
    print('Saved',r[1],flush=True)
for subject in SUBJECTS:
    rr=[r for r in records if r[0]==subject]
    assert {(r[4]['velocity_amplitude_m_s'],r[4]['direction']) for r in rr}=={
        (.05,'up'),(.05,'down'),(.1,'up'),(.1,'down'),
    } and len(rr)==4
    fig,axs=plt.subplots(7,4,figsize=(26,16),layout='constrained')
    for j,r in enumerate(rr):draw(axs[:,j],r)
    fig.suptitle(f'{subject} — COP・COM：変位1 Hz LP → 微分 ｜ 頭部：加速度1 Hz LP（変位なし）',fontsize=16)
    save(fig,subject+'_lp1_head_lp1_overview')
method='COP・COM変位：全収録区間にカットオフ1 Hz、4次Butterworthをsosfiltfiltで往復適用（ゼロ位相）してから数値微分し、刺激区間を切り出す。往復処理後の1 Hz振幅比は0.5（約−6 dB）、0.5 Hzは約0.996。刺激は記録値。頭部は外部IMUセンサZ軸のカウント値を記録時のOEM感度・ゼロ値でm/s²換算した比力であり、重力成分を含む。全収録区間にCOP・COMと同じ1 Hz・4次Butterworthの往復ローパスを適用してから切り出す。重力補正・平均除去なし。生加速度もCSVに保持。センサ固定軸であり、姿勢変化時の実験室AP加速度ではない。頭部変位はこの版の図とCSVから除外。COP/COM推定式・時計同期は前版と同じ。'
(OUT/'method.json').write_text(json.dumps(dict(method=method,checks=checks),ensure_ascii=False,indent=2),encoding='utf-8')
html='<meta charset="utf-8"><title>1 Hz LP・頭部加速度1 Hz LP</title><style>body{font:16px/1.7 sans-serif;margin:30px}img{width:100%}p{max-width:1200px}</style><h1>1 Hz LP・頭部加速度1 Hz LP</h1><p>'+method+'</p><a href="all_lp1_head_lp1_svg.zip">全SVG ZIP</a>'
for subject in SUBJECTS:
    name=subject+'_lp1_head_lp1_overview';html+=f'<h2>{subject}</h2><a href="{name}.svg">ベクターSVG</a><img src="{name}.png">'
    for r in [r for r in records if r[0]==subject]:
        name=r[2]+'_lp1_head_lp1';html+=f'<h3>{r[1]}</h3><a href="{name}.svg">SVG</a> / <a href="{name}.csv">CSV</a><img src="{name}.png">'
(OUT/'index.html').write_text(html,encoding='utf-8')
files=sorted(OUT.glob('*.svg'));assert len(files)==15 and len(records)==12
assert all(not ET.parse(f).getroot().findall('.//{http://www.w3.org/2000/svg}image') for f in files)
with zipfile.ZipFile(OUT/'all_lp1_head_lp1_svg.zip','w',zipfile.ZIP_DEFLATED) as zz:
    for f in files:zz.write(f,f.name)
# Link latest version from the existing report without removing earlier figures.
index=BASE/'index.html';text=index.read_text(encoding='utf-8');link='<p><a href="lp1_head_lp1/index.html">最新版：1 Hz LP・頭部加速度1 Hz LP（頭部変位なし）</a></p>'
if link not in text:index.write_text(link+text,encoding='utf-8')
print('Verified 12 trials, 15 fully vector SVGs. Output:',OUT,flush=True)
