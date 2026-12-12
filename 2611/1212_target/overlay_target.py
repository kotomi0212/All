from pathlib import Path
import sys
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'1211_seguchi_repeats'))
from analyze_target_com import load,SOURCE,np,pd,plt,reconstruct,GRAVITY,DEFAULT_DELAY
t=np.arange(-1000,13000)/100
base=(t>=-8)&(t< -1)
signals=[]
for p in sorted(SOURCE.glob('20261212_seguchi_ap_stepped_sine_5cm_s_5cycles_up_*')):
    m,(ct,c,qt,v,x,*_)=load(p)
    mass=m['weight_estimate']['body_mass_kg']
    height=m['participant']['height_cm']/100
    mb,lb,jb=.978*mass,.513*height,.0473*mass*height**2
    y,dy=reconstruct(t,np.interp(t,ct,c),mb*GRAVITY/(jb/lb+mb*lb),DEFAULT_DELAY,orders=(0,1))
    signals.append([np.interp(t,qt,x,left=0),y-y[base].mean(),dy])
T=m['stimulus']['duration_s']
k=(t>=0)&(t<=T)
w=np.mean(signals,axis=0)*1000
assert len(signals)==15 and np.allclose(w[1,(t>=-8)&(t<129)],pd.read_csv(out/'pointwise_mm.csv').observed_mean)
x,y,dy=w[:,k]
t=t[k]
print(y.min(),y.max(),dy.min(),dy.max())
for a,label,name in [(y,'目標重心変位 [mm]','position'),(dy,'目標重心速度 [mm/s]','velocity')]:
    fig,ax=plt.subplots(figsize=(16,4.5))
    fig.subplots_adjust(left=.065,right=.93,top=.78,bottom=.16)
    right=ax.twinx()
    for j,b in enumerate(m['stimulus']['frequency_blocks']):
        start,end=b['analysis_interval_s']
        ax.axvspan(start,end,color=['#eaf4f8','#fcf5e9'][j%2])
        ax.text((start+end)/2,1.04,f"{b['frequency_hz']} Hz",ha='center',transform=ax.get_xaxis_transform(),fontsize=12)
    ax.set(xlim=(0,T),xticks=np.arange(0,121,10),xlabel='刺激開始からの時間 [s]')
    ax.grid(axis='x',alpha=.2)
    ax.axhline(0,color='#8999a0',lw=.8)
    limit=np.ceil(max(abs(a))*1.08*2)/2
    for axis,data,text,color,bound,style in [(ax,x,'視覚刺激変位 [mm]','#005688',90,'--'),(right,a,label,'#be401b',limit,'-')]:
        axis.plot(t,data,style,color=color,lw=1.7,label=text)
        axis.set_ylim(-bound,bound)
        axis.set_ylabel(text,color=color,fontsize=12)
        axis.tick_params(axis='y',colors=color)
    fig.legend(loc='upper center',ncol=2,frameon=False,fontsize=13,handlelength=4)
    fig.text(.065,.93,'011–025　15試行平均',fontsize=11)
    fig.savefig(out/f'visual_x_target_{name}.png',dpi=180)
    fig.savefig(out.parent.parent/f'tmp/vx_{name}.png',dpi=45)
