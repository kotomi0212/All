import matplotlib.patheffects as pe
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
plt.rcParams['font.family']='Meiryo'
p=next((out.parents[1]/'research_sync/recordings/saved').glob('20261212_seguchi_ap_stepped_sine_5cm_s_5cycles_up_011/*metadata.json'))
m=json.loads(p.read_text(encoding='utf-8-sig'))
T=m['stimulus']['duration_s']
blocks=m['stimulus']['frequency_blocks']
data=np.load(out/'wavelet.npz')
time,freq,A=[data[k] for k in ('time_s','frequency_hz','target_mm')]
edges=[0]+[b['analysis_interval_s'][0] for b in blocks[1:]]+[T]
levels=[b['frequency_hz'] for b in blocks]
print(edges,levels)
fig,ax=plt.subplots(figsize=(15,5.6))
fig.subplots_adjust(left=.065,right=.89,bottom=.16,top=.82)
im=ax.pcolormesh(time,freq,A,shading='auto',cmap='inferno',vmin=0)
cb=fig.colorbar(im,cax=fig.add_axes([.907,.16,.015,.66]))
cb.set_label('目標重心変位の局所振幅 [mm]',fontsize=11)
for b in blocks:
    a,e=b['analysis_interval_s']
    ax.axvline(a,color='white',alpha=.35,lw=.8,ls='--')
    ax.text((a+e)/2,1.025,f"{b['frequency_hz']} Hz",transform=ax.get_xaxis_transform(),ha='center',fontsize=11)
ax.axvline(e,color='white',alpha=.35,lw=.8,ls='--')
ax.step(edges,levels+[levels[-1]],where="post",color='white',lw=2.1,path_effects=[pe.Stroke(linewidth=3.5,foreground='#18152b99'),pe.Normal()])
ax.set(xlim=(0,T),ylim=(.05,.8),xticks=np.arange(0,121,10),yticks=np.arange(.1,.81,.1),xlabel='刺激開始からの時間 [s]',ylabel='周波数 [Hz]')
fig.suptitle('目標重心変位の連続ウェーブレット変換　｜　白線：視覚刺激の設定周波数',fontsize=16,y=.974)
fig.text(.065,.035,'011–025　15試行平均　／　複素Morlet　　白線は開始・終了ランプを含む設定周波数。両端付近は窓の影響を受けます。',color='#435365')
fig.savefig(out/'wavelet_step.png',dpi=200)
fig.savefig(out.parent.parent/'tmp/wavelet_preview.png',dpi=58)

