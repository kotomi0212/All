from identify_target import *
rows=[]
for name,wt in [('SE',se**-2),('coherence',d.coherence.values),('uniform',np.ones(5))]:
    def calc(ix):
        A=-np.sum(wt[ix]*s[ix].imag*g[ix].imag)/np.sum(wt[ix]*abs(s[ix])**2)
        B=np.average(g[ix].real,weights=wt[ix])
        P=fit(ix,w=wt**-.5)
        return A,B,P,np.array([-A*s,B-A*s,model(P,f)])
    A,B,P,H=calc(allf)
    V=np.column_stack([calc(f!=x)[3][:,i] for i,x in enumerate(f)])
    print(name,wt/wt.sum(),A,B,P)
    for key,h,v in zip(['D','PD','BP'],H,V):
        def score(x):return 100*(1-np.linalg.norm(x-g)/np.linalg.norm(g-g.mean()))
        def rel(x):return 100*(1-np.linalg.norm((x-g)*np.sqrt(d.coherence))/np.linalg.norm(g*np.sqrt(d.coherence)))
        rows.append([name,key,score(h),score(v),rel(h),rel(v),A if key!='BP' else None,B if key=='PD' else None,*(P if key=='BP' else [None]*4)])
res=pd.DataFrame(rows,columns='weight model FIT CV_FIT coh_relative CV_coh_relative a b K fn zeta delay'.split())
res.to_csv(dest/'weight_comparison.csv',index=False)
print(res.iloc[:,:6].round(3).to_string(index=False))
