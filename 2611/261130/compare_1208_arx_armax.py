"""AR/ARMA/ARX/ARMAX prediction-error comparison on December 8 only.

Outer test: opposite direction, per subject. Inner selection: first 3 cycles
fit, last 2 cycles validate, all seven frequencies in training trial.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import json
from html import escape
import numpy as np
import pandas as pd
from scipy.signal import lfilter, resample_poly, freqz
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'1208_com_response'
SOURCE=ROOT.parent/'research_sync/recordings/saved'
OUT=ROOT/'1208_arx_armax'
FS=5
plt.rcParams.update({'font.family':'Meiryo','font.size':10})

def stable_poly(theta):
    a=np.array([1.])
    for k in np.tanh(theta):
        a=np.r_[a,0]+k*np.r_[0,a[::-1]]
    return a

def to_theta(a):
    if len(a)==1:return np.array([])
    poles=np.roots(a)
    poles=np.where(abs(poles)>=.995,poles*.995/np.maximum(abs(poles),1e-12),poles)
    a=np.poly(poles).real;ks=[]
    for order in range(len(a)-1,0,-1):
        k=float(np.clip(a[-1],-.999,.999));ks.append(k)
        a=np.r_[1,(a[1:-1]-k*a[-2:0:-1])/(1-k*k)]
    return np.arctanh(ks[::-1])

def decode(p,order):
    na,nb,nc,nk=order
    a=stable_poly(p[:na]);b=np.r_[np.zeros(nk),p[na:na+nb]] if nb else np.array([0.])
    c=stable_poly(p[na+nb:na+nb+nc]);d=p[-1]
    return a,b,c,d

def errors(p,order,t,u,y):
    a,b,c,d=decode(p,order)
    return lfilter(a,c,y)-lfilter(b,c,u)-lfilter([d],c,np.ones(len(y)))

def initial(order,segments):
    na,nb,nc,nk=order;design=[];target=[]
    lag=max(na,nb+nk,1)
    for t,u,y in segments:
        for j in range(lag,len(y)):
            design.append(np.r_[-y[j-np.arange(1,na+1)],u[j-nk-np.arange(nb)] if nb else [],1])
            target.append(y[j])
    v=np.linalg.lstsq(np.asarray(design),target,rcond=None)[0]
    return np.r_[to_theta(np.r_[1,v[:na]]),v[na:na+nb],np.zeros(nc),v[-1]]

def estimate(order,segments):
    p0=initial(order,segments);na,nb,nc,nk=order
    lower=np.r_[np.full(na,-4.5),np.full(nb,-np.inf),np.full(nc,-4.5),-np.inf]
    upper=np.r_[np.full(na,4.5),np.full(nb,np.inf),np.full(nc,4.5),np.inf]
    p0=np.maximum(np.minimum(p0,np.where(np.isfinite(upper),upper-1e-6,upper)),np.where(np.isfinite(lower),lower+1e-6,lower))
    burn=max(na,nb+nk,nc,5)
    def fun(p):return np.concatenate([errors(p,order,*seg)[burn:] for seg in segments])
    result=least_squares(fun,p0,bounds=(lower,upper),max_nfev=220,ftol=1e-7,xtol=1e-7,gtol=1e-7)
    return result.x,dict(success=bool(result.success),nfev=result.nfev,cost=result.cost,optimality=result.optimality)

def get_trial(name):
    df=pd.read_csv(DATA/f'{name}_timeseries.csv')
    meta=json.loads((SOURCE/name/f'{name}_metadata.json').read_text(encoding='utf-8-sig'))
    t=df.time_s.to_numpy()[::20]
    u=resample_poly(df.input_displacement_m.to_numpy(),1,20,padtype='line')
    y=resample_poly(df.estimated_com_m.to_numpy(),1,20,padtype='line')
    assert len(t)==len(u)==len(y)
    return t,u,y,meta

def parts(trial,umean,ymean,uscale,yscale,first_three=False):
    t,u,y,meta=trial;result=[]
    for bl in meta['stimulus']['frequency_blocks']:
        lo,hi=bl['analysis_interval_s']
        if first_three:hi=lo+3/bl['frequency_hz']
        keep=(t>=lo)&(t<hi)
        result.append((t[keep],(u[keep]-umean)/uscale,(y[keep]-ymean)/yscale))
    return result

def validation(p,order,trial,means):
    t,u,y,meta=trial;um,ym,us,ys=means;u=(u-um)/us;y=(y-ym)/ys
    e=errors(p,order,t,u,y);mask=np.zeros(len(t),bool)
    for bl in meta['stimulus']['frequency_blocks']:
        lo,hi=bl['analysis_interval_s'];mask|=(t>=lo+3/bl['frequency_hz'])&(t<hi)
    return np.mean(e[mask]**2)

def correlations(e,u,mask):
    # Never correlate across gaps between frequency blocks.
    ac=[];xc=[]
    for lag in range(26):
        good=mask[lag:]&mask[:len(mask)-lag] if lag else mask
        a=e[lag:][good];b=e[:len(e)-lag][good];v=u[:len(u)-lag][good]
        ac.append(np.corrcoef(a,b)[0,1] if len(a)>5 else np.nan)
        xc.append(np.corrcoef(a,v)[0,1] if len(a)>5 else np.nan)
    return np.asarray(ac),np.asarray(xc)

def test_model(p,order,trial,means):
    t,u,y,meta=trial;um,ym,us,ys=means;uu=(u-um)/us;yy=(y-ym)/ys
    e=errors(p,order,t,uu,yy);pred=y-e*ys
    a,b,c,d=decode(p,order)
    sim=(lfilter(b,a,uu)+lfilter([d],a,np.ones(len(t))))*ys+ym
    mask=np.zeros(len(t),bool)
    for bl in meta['stimulus']['frequency_blocks']:
        lo,hi=bl['analysis_interval_s'];mask|=(t>=lo+1/bl['frequency_hz'])&(t<hi)
    target=y[mask];pred_error=(y-pred)[mask];sim_error=(y-sim)[mask]
    rmse=lambda z:np.sqrt(np.mean(z*z))
    # A deliberately simple input-free baseline uses the last measured sample.
    persistence=y-np.r_[y[0],y[:-1]]
    ac,xc=correlations(e,uu,mask)
    metrics=dict(test_n=int(mask.sum()),prediction_rmse_mm=1000*rmse(pred_error),simulation_rmse_mm=1000*rmse(sim_error),prediction_fit_percent=100*(1-np.linalg.norm(pred_error)/np.linalg.norm(target-target.mean())),simulation_fit_percent=100*(1-np.linalg.norm(sim_error)/np.linalg.norm(target-target.mean())),persistence_rmse_mm=1000*rmse(persistence[mask]),residual_acf_max_abs_1_5s=float(np.max(abs(ac[1:]))),residual_input_corr_max_abs_0_5s=float(np.max(abs(xc))),max_pole_radius=float(max(abs(np.roots(a)))) if len(a)>1 else 0)
    metrics.update(simulation_bias_mm=float(np.mean(sim_error)*1000),simulation_shape_fit_percent=100*(1-np.linalg.norm(sim_error-sim_error.mean())/np.linalg.norm(target-target.mean())))
    return metrics,pd.DataFrame(dict(time_s=t,measured_com_m=y,predicted_com_m=pred,simulated_com_m=sim,prediction_residual_m=y-pred,score=mask)),ac,xc

def validate():
    rng=np.random.default_rng(1208);t=np.arange(3000)/FS
    u=rng.normal(size=len(t));a=np.array([1,-1.2,.4]);b=np.array([0,.25,.1]);c=np.array([1,.3,-.1]);y=lfilter(b,a,u)+lfilter(c,a,rng.normal(scale=.12,size=len(t)))
    assert np.allclose(stable_poly(to_theta(a)),a)
    order=(2,2,2,1);p,info=estimate(order,[(t,u,y)])
    aa,bb,cc,d=decode(p,order)
    assert info['success'] and np.max(abs(aa-a))<.12 and np.max(abs(bb-b))<.06
    e=errors(p,order,t,u,y)
    # Independent direct ARMAX recursion: A y = B u + C e + d.
    yp=np.zeros(len(y))
    for i in range(10,len(y)):
        yp[i]=-np.dot(aa[1:],y[i-np.arange(1,3)])+np.dot(bb,u[i-np.arange(len(bb))])+np.dot(cc[1:],e[i-np.arange(1,3)])+d
    assert np.allclose(yp[10:],y[10:]-e[10:],atol=1e-9)
    return dict(order=order,A_true=a.tolist(),A_estimated=aa.tolist(),B_true=b.tolist(),B_estimated=bb.tolist(),C_true=c.tolist(),C_estimated=cc.tolist(),optimizer=info,recursion_check='passed')

def main():
    OUT.mkdir(exist_ok=True)
    checks=validate();(OUT/'synthetic_validation.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    names=sorted(p.name.removesuffix('_timeseries.csv') for p in DATA.glob('20261208_*_timeseries.csv'))
    trials={name:get_trial(name) for name in names};assert len(trials)==8
    configs=dict(AR=[(p,0,0,0) for p in (2,4,6)],ARMA=[(p,0,2,0) for p in (2,4)],ARX=[(p,2,0,nk) for p in (2,4) for nk in (0,1,2)],ARMAX=[(p,2,2,nk) for p in (2,4) for nk in (0,1,2)])
    results=[];candidates=[];coefficients=[];frfs=[]
    for train_name,train in trials.items():
        subject=train[3]['participant']['subject'];direction=train[3]['stimulus']['direction']
        test_name=next(name for name,tr in trials.items() if tr[3]['participant']['subject']==subject and tr[3]['stimulus']['direction']!=direction)
        test=trials[test_name]
        # Scaling and centering use only inner-training samples.
        raw=parts(train,0,0,1,1,True)
        ucat=np.concatenate([r[1] for r in raw]);ycat=np.concatenate([r[2] for r in raw])
        means=(ucat.mean(),ycat.mean(),ucat.std(),ycat.std());segments=parts(train,*means,True)
        models={};resids={};series={}
        for family,orders in configs.items():
            choices=[]
            for order in orders:
                p,info=estimate(order,segments);loss=validation(p,order,train,means)
                candidates.append(dict(subject=subject,train_direction=direction,family=family,order=str(order),validation_mse_scaled=loss,**info))
                if info['success'] and np.isfinite(loss):choices.append((loss,order))
            if not choices:raise RuntimeError(f'No converged {family} candidate: {train_name}')
            loss,order=min(choices,key=lambda z:z[0])
            p,info=estimate(order,parts(train,*means))
            if not info['success']:raise RuntimeError(f'Final fit failed: {train_name} {family}')
            metrics,data,ac,xc=test_model(p,order,test,means)
            row=dict(subject=subject,train_trial=train_name,test_trial=test_name,train_direction=direction,test_direction=test[3]['stimulus']['direction'],family=family,na=order[0],nb=order[1],nc=order[2],nk=order[3],validation_mse_scaled=loss,optimizer_nfev=info['nfev'],**metrics)
            results.append(row);models[family]=row;resids[family]=(ac,xc);series[family]=data
            data.to_csv(OUT/f'{subject}_train_{direction}_{family}_test_timeseries.csv',index=False)
            a,b,c,d=decode(p,order)
            coefficients.append(dict(subject=subject,train_trial=train_name,test_trial=test_name,family=family,order=order,A=a.tolist(),B_scaled=b.tolist(),C=c.tolist(),intercept_scaled=float(d),centering_scaling=list(map(float,means)),sample_rate_hz=FS,optimizer=info))
            for f in np.arange(.1,.71,.1):
                _,h=freqz(b,a,worN=np.array([2*np.pi*f/FS]));h=h[0]*means[3]/means[2]
                frfs.append(dict(subject=subject,train_direction=direction,family=family,frequency_hz=f,gain_m_m=abs(h),phase_deg=np.angle(h,deg=True)))
        plot(subject,direction,models,resids,series)
        pd.DataFrame(results).to_csv(OUT/'metrics.csv',index=False)
        print(subject,direction,'completed',flush=True)
    pd.DataFrame(candidates).to_csv(OUT/'candidate_selection.csv',index=False)
    pd.DataFrame(frfs).to_csv(OUT/'model_frequency_response.csv',index=False)
    (OUT/'coefficients.json').write_text(json.dumps(coefficients,indent=2),encoding='utf-8')
    df=pd.DataFrame(results);report(df)
    print(df[['subject','train_direction','family','prediction_rmse_mm','simulation_fit_percent']].to_string(index=False))

def plot(subject,direction,models,resids,series):
    fig,axs=plt.subplots(3,2,figsize=(13,11),layout='constrained')
    first=series['AR'];t=first.time_s
    for ax in axs[0]:ax.plot(t,first.measured_com_m*1000,color='black',label='実測推定COM',lw=1)
    for family,data in series.items():
        axs[0,0].plot(t,data.predicted_com_m*1000,label=family,lw=.7,alpha=.75)
        axs[0,1].plot(t,data.simulated_com_m*1000,label=family,lw=.8)
        ac,xc=resids[family];axs[1,0].plot(np.arange(len(ac))/FS,ac,label=family);axs[1,1].plot(np.arange(len(xc))/FS,xc,label=family)
    axs[0,0].set(title='1ステップ（0.2秒先）予測：過去COM使用',ylabel='COM [mm]',xlabel='時間 [s]')
    axs[0,1].set(title='自由シミュレーション：テストCOM不使用・初期状態ゼロ',ylabel='COM [mm]',xlabel='時間 [s]')
    axs[1,0].set(title='予測残差の自己相関（参考）',xlabel='ラグ [s]',ylim=(-1,1));axs[1,1].set(title='過去入力と予測残差の相関（参考）',xlabel='入力の先行時間 [s]',ylim=(-1,1))
    labels=list(models);xx=np.arange(len(labels))
    axs[2,0].bar(xx,[models[k]['prediction_rmse_mm'] for k in labels]);axs[2,0].axhline(models['AR']['persistence_rmse_mm'],color='red',ls='--',label='直前COM保持');axs[2,0].set(xticks=xx,xticklabels=labels,ylabel='未使用試行RMSE [mm]',title='1ステップ予測誤差（小さいほど良い）');axs[2,0].legend()
    axs[2,1].bar(xx,[models[k]['simulation_shape_fit_percent'] for k in labels]);axs[2,1].axhline(0,color='black',lw=.7);axs[2,1].set(xticks=xx,xticklabels=labels,ylabel='平均差除外の形状Fit [%]',title='形状診断：テスト平均で定数差のみ補正（参考）')
    for ax in axs.flat:ax.grid(alpha=.2)
    for ax in axs[:2].flat:ax.legend(fontsize=8)
    fig.suptitle(f'{subject}: {direction}で学習 → 逆方向の未使用試行で評価／12月8日のみ')
    fig.savefig(OUT/f'{subject}_train_{direction}.png',dpi=135);plt.close(fig)

def report(df):
    text='''<h1>12月8日：AR・ARX・ARMAX比較</h1><p>4名の段階正弦波8試行のみ。各被験者について上り→下り、下り→上りを別々に評価。2つの評価方向は学習データを共有するため独立な反復8回ではない。自然動揺をノイズ経路で表す仮説の探索であり、自然動揺の完全分離や生理機構の同定ではない。</p>
<h2>モデルと評価</h2><p>AR: Ay=d+e、ARMA: Ay=d+Ce、ARX: Ay=Bu+d+e、ARMAX: Ay=Bu+d+Ce。ARMAはARMAXと同じ次数2のMAノイズ表現を持つ入力なし比較。ARXだけをARと比較することに加え、ARMAXをARMAとも比較して入力の寄与を見る。</p><p>前回保存した12月8日の刺激変位・推定COM（100 Hz）を使用。resample_polyのアンチエイリアスFIRで5 Hzへ変換。オフラインフィルタは未来側サンプルを使うため、0.2秒先予測は実時間予測の性能を示さず、元の100 Hzデータより滑らかになる。全モデル同じ処理、直前値保持も比較。モデルのnkは0/1/2サンプルの候補で、生理的遅延とは解釈しない。</p><p>外側テストは逆方向の別試行。次数選択にはテスト試行を使わない。学習方向の各周波数の最初3周期で係数推定、最後2周期の1ステップ残差で候補を選択。その後学習方向の全5周期で再推定。候補はAR次数2/4/6、ARMA次数2/4・MA次数2、ARX/ARMAXはAR次数2/4・入力係数2個・遅延0/1/2、ARMAXのMA次数2。少数候補の探索であり最適次数の保証はない。</p><p>スケーリング・平均は内側学習区間のみで決定。テスト平均による再調整なし。各周波数ブロックを別実験として予測誤差最小化し、最初max(次数,5)サンプルを条件付き初期化の過渡として除外。内側検証と外側評価の残差は連続試行全体から計算し、過去の実測COM・残差は予測に使用可能。外側評価は各ブロックの先頭1周期を除外し、同じ区間で全モデルを比較する。</p><p>AR/ARXも安定性制約付き予測誤差最小化、ARMAXはe=(Ay−Bu−d)/Cの二乗和をSciPy least_squaresで最小化。AとCは反射係数のtanh表現により安定・可逆に制約。MATLAB armaxと同一の実装ではなく、条件付き初期化・局所解に依存する。候補別の収束と選択結果も保存。自然動揺はノイズ以外にドリフト等も含むため、残差を純粋な自然動揺と呼ばない。</p><p>自由シミュレーションはBu/Aとd/A、ノイズe=0・試行開始の状態ゼロ。テストCOMで初期状態やオフセットを最適化しない。AR/ARMAは入力なしで平均への応答だけになる。Fit=100×(1−誤差ノルム/実測の平均差ノルム)。負値はテスト平均の誤差水準より悪い。R²ではない。シミュレーションには基準位置・初期状態・ドリフトの違いも影響する。</p><p>残差の自己相関・入力相関は記述指標。周波数ブロックの境界・隙間をまたぐ組は除外。正式な独立標本の有意性検定は行わない。ノイズ表現が適切か、入力情報が残るかを参考として見る。</p>
<h2>読む順序</h2><ol><li>ARXがARより、ARMAXがARMAより未使用試行の誤差を減らすか。</li><li>その差が予測だけでなく自由シミュレーションにも現れるか。予測だけ良い場合は過去COMを追っている可能性がある。</li><li>残差の自己相関や入力相関が残るか。残ればモデル・次数・定常性等を再検討。</li><li>上り学習と下り学習で結論が変わるか。変わるなら安定した刺激応答とはまだ言えない。</li></ol>
<p><a href="metrics.csv">評価値</a> / <a href="candidate_selection.csv">候補別内側検証・収束</a> / <a href="coefficients.json">係数・スケール</a> / <a href="model_frequency_response.csv">モデル周波数応答</a> / <a href="synthetic_validation.json">合成ARMAXでの検証</a></p>
<p>参考：<a href="https://www.mathworks.com/help/ident/ref/armax.html">ARMAX予測誤差法</a>、<a href="https://www.mathworks.com/help/ident/ug/compare-simulated-output-with-measured-data.html">未使用データでのシミュレーション比較</a>、<a href="https://www.mathworks.com/help/ident/ref/resid.html">予測残差の確認</a>。</p>'''
    text+='<p>自由シミュレーションの定数位置ずれの影響を分けるため、simulation_bias_mmとsimulation_shape_fit_percentも保存。後者は評価区間の実測・シミュレーションそれぞれの平均を引いた形状比較で、テスト出力を使う事後的な診断。独立した自由予測精度として扱わない。これでも低い場合は定数オフセットだけの問題ではない。</p>'
    pivot=df.pivot(index=['subject','train_direction'],columns='family',values='prediction_rmse_mm')
    arx=100*(pivot.AR-pivot.ARX)/pivot.AR;armax=100*(pivot.ARMA-pivot.ARMAX)/pivot.ARMA
    text+=f'<h2>今回の要点</h2><p>入力追加で1ステップ予測RMSEが減った評価方向は、ARX対ARで{int((arx>0).sum())}/8、ARMAX対ARMAで{int((armax>0).sum())}/8。改善率はそれぞれ{arx.min():.2f}〜{arx.max():.2f}%、{armax.min():.2f}〜{armax.max():.2f}%（正が改善）。8方向は独立反復ではないため統計的有意差を意味しない。</p><p>少数次数候補・安定性制約・今回の前処理の範囲では、刺激入力の寄与は一貫して改善をもたらしていない。ARMAXが適用できない、視覚応答が存在しない、自然動揺を生理的に分離できた、のいずれも意味しない。次数・雑音構造・順序効果や非定常性等に依存する探索結果。</p>'
    cols=['subject','train_direction','family','na','nb','nc','nk','prediction_rmse_mm','simulation_rmse_mm','simulation_fit_percent','simulation_shape_fit_percent','simulation_bias_mm','residual_acf_max_abs_1_5s','residual_input_corr_max_abs_0_5s']
    text+='<h2>未使用試行の評価</h2>'+df[cols].to_html(index=False,float_format=lambda x:f'{x:.4g}')
    for (subject,direction),z in df.groupby(['subject','train_direction']):
        text+=f'<h2>{escape(subject)}：{escape(direction)}で学習</h2><img src="{subject}_train_{direction}.png">'
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>1208 ARX ARMAX</title><style>body{font:16px/1.65 sans-serif;max-width:1300px;margin:30px auto;padding:0 20px;color:#243849}img{width:100%}table{display:block;overflow:auto;border-collapse:collapse}td,th{padding:7px;border:1px solid #ccd5dd}th{background:#edf3f7}</style>'+text,encoding='utf-8')

if __name__=='__main__':main()
