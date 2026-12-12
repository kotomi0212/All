from pathlib import Path
import sys
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'1211_seguchi_repeats'))
from analyze_target_com import target_signal,load,SOURCE,np,pd,plt
t=np.arange(-1000,13000)/100
base=(t>=-8)&(t< -1)
signals=[]
for p in sorted(SOURCE.glob('20261212_seguchi_ap_stepped_sine_5cm_s_5cycles_up_*')):
    m,(ct,c,qt,v,*_)=load(p)
    y=target_signal(m,t,ct,c)
    signals.append([np.interp(t,qt,v,left=0),y-y[base].mean()])
w=np.array(signals)*1000
assert len(w)==15 and np.allclose(w.mean(0)[1,(t>=-8)&(t<129)],pd.read_csv(out/'pointwise_mm.csv').observed_mean)
T=m['stimulus']['duration_s']
for overlay in [False,True]:
    fig,axes=plt.subplots(2,1,sharex=True,figsize=(16,5.6),height_ratios=[1,1.35])
    fig.subplots_adjust(left=.075,right=.985,bottom=.13,top=.82,hspace=.13)
    for i,ax in enumerate(axes):
        for j,b in enumerate(m['stimulus']['frequency_blocks']):
            a,e=b['analysis_interval_s']
            ax.axvspan(a,e,color=['#e6f3f7','#faf3e6'][j%2])
            if not i: ax.text((a+e)/2,1.05,f"{b['frequency_hz']} Hz",ha='center',transform=ax.get_xaxis_transform(),fontsize=12)
        if overlay: ax.plot(t,w[:,i].T,color='#728da1',alpha=.32,lw=.65)
        ax.axhline(0,color='#677e88',lw=.65)
        ax.plot(t,w.mean(0)[i],color=['#004564','#bf461f'][i],lw=1.65)
        ax.grid(alpha=.22)
        ax.set(xlim=(0,T),xticks=np.arange(0,121,10),ylabel=['視覚速度 [mm/s]','目標重心変位 [mm]'][i])
    axes[0].set(ylim=(-58,58),yticks=[-50,-25,0,25,50])
    axes[1].set(ylim=(-1,1.5),yticks=np.arange(-1,1.6,.5),xlabel='刺激開始からの時間 [s]')
    fig.suptitle('前後方向　｜　011–025　　15試行平均'+('　（淡線は各試行・表示範囲外あり）' if overlay else ''),fontsize=15,y=.965)
    fig.savefig(out/('velocity_target_trials.png' if overlay else 'velocity_target.png'),dpi=180)
    if not overlay: fig.savefig(out.parent.parent/'tmp/vt_preview.png',dpi=50)
