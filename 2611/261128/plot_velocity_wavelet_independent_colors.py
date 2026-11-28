from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
R=Path(__file__).resolve().parent;O=R/'wavelet_velocity_com_velocity_hp0p02'
plt.rcParams.update({'font.family':'Meiryo','font.size':10})
paths=sorted(O.glob('*_com_cwt.npz'),key=lambda p:int(p.name.split('_')[-3]))
assert len(paths)==12
fig,axes=plt.subplots(12,2,figsize=(19,35),layout='constrained')
for i,p in enumerate(paths):
    stem=p.name.removesuffix('_com_cwt.npz')
    inp=np.load(R/'wavelet_input_velocity'/f'{stem}_cwt.npz');out=np.load(p)
    single,aa=plt.subplots(1,2,figsize=(18,5),layout='constrained')
    title=stem.replace('20261128_seguchi_100s_sweep_','')
    for targets,owner in [(axes[i],fig),(aa,single)]:
        for k,(data,label) in enumerate([(inp,'刺激速度'),(out,'COM速度（HP 0.02 Hz）')]):
            t=data['time_s'];f=data['frequency_hz'];mask=f<=.6
            power=data['power'][mask];assert np.isfinite(power).all()
            ax=targets[k]
            options={'norm':LogNorm(vmin=float(power.max())*1e-4,vmax=float(power.max()),clip=True)} if k==1 else {'vmin':0,'vmax':float(power.max())}
            mesh=ax.pcolormesh(t[::9],f[mask],power[:,::9],shading='auto',cmap='magma',rasterized=True,**options)
            ax.set(title=title+' ／ '+label,xlabel='時間 t [s]',ylabel='周波数 f [Hz]',xlim=(0,100),ylim=(.02,.6))
            for edge in [10,95]:ax.axvline(edge,color='white',ls=':',lw=.7,alpha=.7)
            bar=owner.colorbar(mesh,ax=ax,label='パワー |W|²（対数色表示）' if k==1 else 'パワー |W|²（線形色表示）',shrink=.85)
            if k==0:
                bar.formatter.set_powerlimits((-2,3));bar.update_ticks()
    single.suptitle('左：刺激速度 ／ 右：COM速度（左のパワーは線形・右は対数、左右独立）')
    single.savefig(O/f'{stem}_velocity_com_cwt.png',dpi=150);plt.close(single)
fig.suptitle('刺激速度とCOM速度：左のパワーは線形・右は対数（左右独立）',fontsize=15)
fig.savefig(O/'all_12_velocity_com_wavelet.png',dpi=120);plt.close(fig)
p=O/'method.json';m=json.loads(p.read_text(encoding='utf-8'));m['normalization']='Display raw abs(CWT)^2; no maximum normalization. Stored relative_power arrays retained but not used in plots.';m['color_limits']='Left: linear 0 to max. Right: LogNorm max*1e-4 to max (4 decades), values below lower limit clipped to lowest color. Each panel independent, displayed 0.02-0.6 Hz.';p.write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8')
p=O/'index.html';s=p.read_text(encoding='utf-8').replace('各信号内の最大パワーを1に正規化。色で絶対パワーは比較できません。','最大値1への正規化なし。左右それぞれ独立のカラーバーでウェーブレットパワー |W|² を表示。');s=s.replace('左はパワーを対数色表示（最大値の1万分の1〜最大値）、右は線形色表示。','左は線形色表示、右はパワーを対数色表示（最大値の1万分の1〜最大値）。');p.write_text(s,encoding='utf-8')
print(O)
