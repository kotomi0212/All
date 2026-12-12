from pathlib import Path
import sys
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'1211_seguchi_repeats'))
from analyze_target_com import target_signal, load, SOURCE, np, pd, plt, fit
dest=out/'cycles'
dest.mkdir(exist_ok=True)
t=np.arange(-1000,13000)/100
freq=np.arange(1,6)/10
Z=np.empty((2,5,5,15,2),complex)
raw=np.empty((5,15),complex)
for i,p in enumerate(sorted(SOURCE.glob('20261212_seguchi_ap_stepped_sine_5cm_s_5cycles_up_*'))):
    m,(ct,c,qt,v,*_)=load(p)
    assert m['participant']['trial_number']==11+i
    y=target_signal(m,t,ct,c)
    u=np.interp(t,qt,v,left=0)
    for j,b in enumerate(m['stimulus']['frequency_blocks']):
        f=freq[j]
        a,end=b['analysis_interval_s']
        assert b['frequency_hz']==f
        edges=np.r_[a+np.arange(5)/f,end]
        for mode in range(2):
            for k in range(5):
                mask=(t>=edges[k])&(t<edges[k+1 if mode==0 else 5])
                z,h,r,_=fit(t[mask],u[mask],y[mask],f)
                assert r[0]>.999
                Z[mode,k,j,i]=z
                if mode and k==2:
                    ph=2*np.pi*f*t[mask]
                    B=np.linalg.lstsq(np.c_[np.ones(len(ph)),np.cos(ph),np.sin(ph)],np.c_[u[mask],y[mask]],rcond=None)[0]
                    raw[j,i]=(B[1,1]-1j*B[2,1])/(B[1,0]-1j*B[2,0])
assert i==14
U,Y=Z[...,0],Z[...,1]
G=1000*Y/U
H=G.mean(-1)
C=abs((Y*U.conj()).sum(-1))**2/((abs(U)**2).sum(-1)*(abs(Y)**2).sum(-1))
assert np.allclose(abs(G[1,2].T).flatten(),pd.read_csv(out/'trial_frf.csv').gain_s*1000)
W=np.random.default_rng(1212).multinomial(15,np.ones(15)/15,10000)/15
rows=[]; detail=[]
deg=lambda x:np.angle(x,deg=True)
for mode,k,j in np.ndindex(2,5,5):
    g=G[mode,k,j]; h=g.mean()
    base=['cycle' if not mode else 'tail',k+1,k+1 if not mode else 5,freq[j]]
    boot=W@g
    ci=lambda x: list(np.percentile(x,[2.5,97.5]))
    rows.append([*base,h.real,h.imag,abs(h),deg(h),C[mode,k,j],g.std(ddof=1)/np.sqrt(15),*ci(boot.real),*ci(boot.imag),abs(np.mean(g/abs(g))),abs(g).std(ddof=1)/abs(g).mean()])
    for i,x in enumerate(g):
        loo=(15*h-x)/14
        detail.append([*base,i+11,x.real,x.imag,abs(x),deg(x),deg(loo),abs(loo)])
keys=['mode','first','last','Hz']
df=pd.DataFrame(rows,columns=keys+' re im gain phase coherence SE re_lo re_hi im_lo im_hi R CV'.split())
df.to_csv(dest/'summary_ms.csv',index=False)
d=pd.DataFrame(detail,columns=keys+' trial re im gain phase phase_without gain_without'.split())
d.to_csv(dest/'trials_ms.csv',index=False)
print(df[(df.Hz==.2)|(df['mode'].eq('tail')&df['first'].eq(3))].round(2).to_string(index=False))
print(d.query("mode=='tail' and first==3 and Hz==0.2").iloc[:,4:].round(1).to_string(index=False))
print('no trend',deg(raw.mean(1)))
for a in np.split(G[1,2,1],3):print(abs(a.mean()),deg(a.mean()),abs(a.mean())**2/np.mean(abs(a)**2))
colors=['#126493','#cb5a1b','#008674','#82529c','#83651a']
for m in range(2):
    fig,ax=plt.subplots(4,1,figsize=(9,10),layout='constrained')
    for l in [0,1,3,4,2]:
        q=df.iloc[m*25:(m+1)*25]
        q=q[q['first']==l+1] if m else q[q.Hz==freq[l]]
        hi=m and l==2
        for a,key,label in zip(ax,['gain','phase','coherence','SE'],['ゲイン [ms]','位相 [°]','試行間コヒーレンス','複素平均のSE [ms]']):
            x=freq if m else np.arange(1,6)
            a.plot(x,q[key],marker='o^sDX'[l],color='#092e58' if hi else colors[l],lw=2.8 if hi else 1.3,ls='none' if m and key=='phase' else ('--' if m and not hi else '-'),label=(['全5周期','後半4周期','後半3周期','後半2周期','最終1周期'][l] if m else f'{freq[l]} Hz'))
            a.set(xticks=x,ylabel=label)
            a.grid(alpha=.2)
    handles,labels=ax[0].get_legend_handles_labels()
    ax[0].legend(*[[a[i] for i in [0,1,4,2,3]] for a in [handles,labels]],ncol=5,loc='lower center',bbox_to_anchor=(.5,1))
    ax[2].set_ylim(0,1)
    for a in [ax[0],ax[3]]:a.set_ylim(bottom=0)
    ax[-1].set_xlabel('提示周波数 [Hz]' if m else '周期番号')
    fig.savefig(dest/('windows.png' if m else 'cycle.png'),dpi=150)
    plt.close(fig)
fig,axes=plt.subplots(2,3,figsize=(14,9),layout='constrained')
for j,ax in enumerate(axes.flat):
    k=min(j,4) if j<5 else 1
    g=G[1,2,k]
    ax.axhline(0,color='#abbac6',lw=.9);ax.axvline(0,color='#abbac6',lw=.9)
    for n,group in enumerate(np.split(g,3)):
        ax.scatter(group.real,group.imag,c=colors[n],marker='o^s'[n],label=['011–015','016–020','021–025'][n],s=42)
    ax.scatter(g.mean().real,g.mean().imag,c='#101d37',marker='*',s=220,edgecolor='white',label='全15試行平均')
    ax.set_aspect('equal')
    if j==5:
        for i,z in enumerate(g):
            dx,dy={0:(-19,-1),1:(-14,6),5:(4,3),6:(-11,5),7:(-21,3),10:(3,-10),11:(4,2)}.get(i,(4,2))
            ax.annotate(str(i+11),(z.real,z.imag),xytext=(dx,dy),textcoords='offset points',fontsize=8)
        ax.set(xlim=(-7,26),ylim=(-20,13))
    else:
        lim=np.ceil(abs(G[1,2]).max()/5)*5
        ax.set(xlim=(-lim,lim),ylim=(-lim,lim))
    ax.set(title=f'{freq[k]} Hz'+('   拡大・試行番号' if j==5 else ''),xlabel='Re G [ms]',ylabel='Im G [ms]')
    ax.grid(alpha=.2)
axes[0,0].legend(fontsize=8,loc='upper left')
fig.suptitle('後半3周期の複素FRF   |   視覚速度 → 目標重心変位')
fig.savefig(dest/'complex.png',dpi=155)
# Paired bootstrap contrasts
pairs=[]
for j,f in enumerate(freq):
    for name,g in [('cycle4-3',G[0,3,j]-G[0,2,j]),('cycle5-4',G[0,4,j]-G[0,3,j]),('cycle5-3',G[0,4,j]-G[0,2,j]),('tail4-tail3',G[1,1,j]-G[1,2,j]),('all-tail3',G[1,0,j]-G[1,2,j])]:
        b=W@g
        pairs.append([f,name,g.mean().real,*ci(b.real),g.mean().imag,*ci(b.imag)])
pd.DataFrame(pairs,columns='Hz contrast re lo_re hi_re im lo_im hi_im'.split()).to_csv(dest/'paired_ms.csv',index=False)
print(np.round(pairs[7][2:],2))
print(deg(np.delete(G[1,2,1],[8,9]).mean()))
