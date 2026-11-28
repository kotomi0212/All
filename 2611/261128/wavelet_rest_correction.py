from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm,LogNorm
R=Path(__file__).resolve().parent;O=R/'wavelet_rest_corrected';O.mkdir(exist_ok=True)
base=np.load(R/'wavelet_rest_reference/rest_mean_power.npz')
bt=base['time_s'];bf=base['frequency_hz'];bp=base['power']
paths=sorted((R/'wavelet_velocity_com_velocity_hp0p02').glob('*_com_cwt.npz'),key=lambda p:int(p.name.split('_')[-3]))
assert len(paths)==12
plt.rcParams.update({'font.family':'Meiryo','font.size':10})
figd,ad=plt.subplots(6,2,figsize=(18,23),layout='constrained')
figr,ar=plt.subplots(6,2,figsize=(18,23),layout='constrained')
audit=[]
for i,p in enumerate(paths):
    stem=p.name.removesuffix('_com_cwt.npz');a=np.load(p)
    assert np.array_equal(a['frequency_hz'],bf)
    t0=a['time_s'];valid=(.6*t0>=bt[0])&(.6*t0<=bt[-1]);t=t0[valid]
    power=a['power'][:,valid]
    reference=np.stack([np.interp(.6*t,bt,row) for row in bp])
    diff=power-reference
    ratio=np.divide(power,reference,out=np.full_like(power,np.nan),where=reference>0)
    np.savez_compressed(O/f'{stem}_rest_corrected.npz',time_s=t,rest_corresponding_time_s=.6*t,frequency_hz=bf,sweep_power=power,rest_mean_power_mapped=reference,difference=diff,ratio=ratio)
    mask=bf<=.6
    dd=diff[mask];rr=ratio[mask]
    vmax=max(float(np.max(abs(dd))),np.finfo(float).tiny)
    good=rr[np.isfinite(rr)&(rr>0)]
    logspan=max(float(np.max(abs(np.log10(good)))),.01)
    normr=LogNorm(vmin=10**(-logspan),vmax=10**logspan)
    title=stem.replace('20261128_seguchi_100s_sweep_','')
    for ax,fig,values,norm,cmap,label in [(ad.flat[i],figd,dd,TwoSlopeNorm(vmin=-vmax,vcenter=0,vmax=vmax),'RdBu_r','パワー差（スイープ − 静止平均）'),(ar.flat[i],figr,rr,normr,'RdBu_r','パワー比（スイープ ÷ 静止平均）')]:
        im=ax.pcolormesh(t[::9],bf[mask],np.ma.masked_invalid(values[:,::9]),shading='auto',norm=norm,cmap=cmap,rasterized=True)
        ax.set(title=title,xlabel='スイープ時刻 t [s]',ylabel='周波数 f [Hz]',xlim=(0,100),ylim=(.02,.6))
        for edge in [10,95]:ax.axvline(edge,color='black',ls=':',lw=.5,alpha=.5)
        cb=fig.colorbar(im,ax=ax,label=label,shrink=.85)
        if fig is figd:cb.formatter.set_powerlimits((-2,3));cb.update_ticks()
        # Upper time axis makes the explicit 5:3 correspondence visible.
        top=ax.secondary_xaxis('top',functions=(lambda x:.6*x,lambda x:x/.6))
        top.set_xlabel('対応する静止時刻 [s]',fontsize=8);top.tick_params(labelsize=8)
    audit.append(dict(trial=stem,n_time=len(t),time_end_s=float(t[-1]),difference_color_limits=[-vmax,vmax],ratio_color_limits=[10**(-logspan),10**logspan],invalid_ratio_count=int(np.sum(~np.isfinite(ratio)))))
figd.suptitle('COM速度ウェーブレットパワー：スイープ − 静止3試行の平均\n時間対応 100秒：60秒＝5：3（静止時刻＝0.6×スイープ時刻）／ 赤：正、青：負',fontsize=15)
figr.suptitle('COM速度ウェーブレットパワー：スイープ ÷ 静止3試行の平均\n時間対応 100秒：60秒＝5：3 ／ 対数色表示：赤＞1、白＝1、青＜1',fontsize=15)
figd.savefig(O/'all_12_power_difference.png',dpi=130);figr.savefig(O/'all_12_power_ratio.png',dpi=130)
plt.close(figd);plt.close(figr)
(O/'method.json').write_text(json.dumps(dict(reference='Pointwise arithmetic mean of linear |W|² across rest trials 007,008,015, same filter and derivative as sweep COM velocity',time_mapping='As requested, sweep:rest horizontal time scale = 5:3. Baseline evaluated at rest t=0.6*sweep t, by linear interpolation; only points inside observed baseline timestamps retained. No frequency rescaling or CWT recomputation.',difference='sweep_power - mapped_rest_mean_power; diverging linear color centered at zero, independent symmetric limits per panel',ratio='sweep_power / mapped_rest_mean_power; nonpositive denominators masked, no pseudocount; logarithmic diverging color with 1 at center and independent reciprocal limits per panel',frequency='Display 0.02-0.6 Hz',normalization='No maximum normalization before averaging, subtraction or division',audit=audit),ensure_ascii=False,indent=2),encoding='utf-8')
(O/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>静止平均との差・比</title><body style="max-width:1800px;margin:auto;font-family:sans-serif"><h1>COM速度：静止平均との差・比</h1><p>静止3試行のパワーを点ごとに算術平均。スイープ100秒と静止60秒を5:3で対応（静止時刻=0.6×スイープ時刻）。色範囲は試行ごとに独立。</p><h2>減算：スイープ − 静止平均</h2><img style="width:100%" src="all_12_power_difference.png"><h2>除算：スイープ ÷ 静止平均</h2><img style="width:100%" src="all_12_power_ratio.png">',encoding='utf-8')
print(O)
