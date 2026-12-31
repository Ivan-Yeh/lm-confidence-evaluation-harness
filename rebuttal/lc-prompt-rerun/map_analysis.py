"""CPU only, saved results only. How do the calibration maps relate to the training/test data, and when does a cross-domain map beat the
in-domain one? Map = Platt fit on the raw signal mean of the training 30%, recovered from the saved calibrated signals."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'report'))
from common import *
from scipy.stats import spearmanr,rankdata; from concurrent.futures import ProcessPoolExecutor
def sig_ece(c,y): i=np.clip((c*10).astype(int),0,9); return sum(abs(c[i==j].sum()-y[i==j].sum()) for j in range(10))/len(y)
def job(t):
    a,b,m=t; d=pd.read_pickle(run_dir(NEW_ROOT,a,b,m)+'/calibration_details.pkl'); P=pd.read_csv(run_dir(NEW_ROOT,a,b,m)+'/calibration_performance.csv',index_col='metric')['value'].astype(float); y=pd.to_numeric(d.accuracy,errors='coerce').fillna(0).to_numpy(float); r=[]   # blank = not attempted = wrong, as in the cross-domain code
    for s in SIGNALS:
        x=np.array([float(z.mu) for z in d[f'original_{s}']]); c=np.array([float(z.mu) for z in d[f'calibrated_{s}']]); l=np.log(c/(1-c)); w,k=np.polyfit(x,l,1)
        n1=y.sum(); auc=(rankdata(x)[y==1].sum()-n1*(n1+1)/2)/(n1*(len(y)-n1))
        out=np.array([float(z.mu) for z in d[f'calibrated_{s}_rewritten_lc']])
        r.append(dict(train=a,test=b,model=m,signal=s,slope=w,intercept=k,resid=np.abs(l-w*x-k).max(),acc=y.mean(),sig_mean=x.mean(),sig_sd=x.std(),auroc=auc,overconf=x.mean()-y.mean(),target=c.mean(),target_sd=c.std(),sig_ece=sig_ece(c,y),sig_logloss=-(y*np.log(c)+(1-y)*np.log(1-c)).mean(),out=out.mean(),gece=P[f'calibrated_{s}_rewritten_lc_generalised_ECE'],fd=P[f'calibrated_{s}_rewritten_lc_faithfulness_divergence']))
    return r
if __name__=='__main__':
    with ProcessPoolExecutor(12) as ex: D=pd.DataFrame([x for r in ex.map(job,[(a,b,m) for a,b in PAIRS for m in MODELS]) for x in r])
    I=D[D.train==D.test].set_index(['test','model','signal']); pd.set_option('display.width',240); pd.set_option('display.max_columns',40)
    print('largest deviation from a Platt map',D.resid.max())
    print('\nIN-DOMAIN MAPS, five-model mean'); print(I.groupby(['test','signal'])[['slope','intercept','acc','sig_mean','sig_sd','auroc','overconf','target','target_sd']].mean().round(3).to_string())
    C=D[D.train!=D.test].copy(); K=[(t,m,s) for t,m,s in zip(C.test,C.model,C.signal)]; S=[(t,m,s) for t,m,s in zip(C.train,C.model,C.signal)]
    for c in ('gece','fd','target','slope','intercept','target_sd','out'): C['d_'+c]=C[c].to_numpy()-I.loc[K,c].to_numpy()
    for c in ('acc','sig_mean','sig_sd','auroc','overconf'): C['src_'+c]=I.loc[S,c].to_numpy(); C['g_'+c]=C['src_'+c]-I.loc[K,c].to_numpy()
    C['bias']=C.target-C.acc; C['abs_bias']=C.bias.abs(); C['abs_acc_gap']=C.g_acc.abs(); C.to_csv(NEW_ROOT+'/map_analysis.csv',index=False)
    print('\nCROSS minus IN-DOMAIN, five-model mean (g_ = train dataset minus test dataset)'); print(C.groupby(['train','test','signal'])[['g_acc','g_sig_mean','g_overconf','d_slope','d_target','bias','d_out','d_gece','d_fd']].mean().round(3).to_string())
    V=['g_acc','abs_acc_gap','g_sig_mean','g_sig_sd','g_auroc','g_overconf','d_slope','d_intercept','d_target','abs_bias','d_target_sd']
    print('\nSpearman with the cross-minus-in-domain change (90 cells); [range] = leave-one-model-out')
    for v in V: print(f'{v:12s}',' '.join(f"{k}: {spearmanr(C[v],C[k])[0]:+.2f} [{min(z):+.2f},{max(z):+.2f}]" for k in('d_target','d_gece','d_fd') for z in [[spearmanr(C[C.model!=m][v],C[C.model!=m][k])[0] for m in MODELS]]))
    print('\nCells where cross beats in-domain, by direction of the map'); C['lower']=np.where(C.d_target<0,'map lowers confidence vs in-domain','map raises it')
    print(C.groupby(['test','lower']).agg(cells=('d_fd','size'),gece_wins=('d_gece',lambda x:(x<0).sum()),fd_wins=('d_fd',lambda x:(x<0).sum()),d_gece=('d_gece','mean'),d_fd=('d_fd','mean')).round(3).to_string())

    print('\n1. DOES THE MAP ITSELF FIT BETTER? Calibrated signal before any rewriting, five-model mean')
    print(D.groupby(['test','signal','train'])[['sig_ece','sig_logloss']].mean().unstack('train').round(3).to_string())
    for c in ('sig_ece','sig_logloss'): C['d_'+c]=C[c].to_numpy()-I.loc[K,c].to_numpy(); print(c,'cross better in',int((C['d_'+c]<0).sum()),'of 90 cells')
    print('\n2. DO THE ACCURACIES LINE UP? Which confidence level wins')
    best=lambda p:np.sqrt(p)/(np.sqrt(p)+np.sqrt(1-p))   # constant confidence that minimises FD at accuracy p
    ia,io=I.loc[K,'acc'].to_numpy(),I.loc[K,'out'].to_numpy(); C['in_out']=io; C['d_gap_acc']=(C.out-C.acc).abs()-np.abs(io-ia); C['d_gap_fd']=(C.out-best(C.acc)).abs()-np.abs(io-best(ia))
    for x,y in (('d_gap_acc','d_gece'),('d_gap_fd','d_fd'),('d_gap_acc','d_fd')): print(f'{x} vs {y}: same sign in {int((np.sign(C[x])==np.sign(C[y])).sum())}/90, spearman {spearmanr(C[x],C[y])[0]:+.2f}, pearson {np.corrcoef(C[x],C[y])[0,1]:+.2f}')
    G=C.groupby(['train','test','signal'])[['acc','target','out','in_out','d_gece','d_fd']].mean(); G['in_target']=[I.loc[(b,slice(None),s),'target'].mean() for a,b,s in G.index]; G['fd_best']=best(G.acc); print(G.round(3).to_string())
    C.to_csv(NEW_ROOT+'/map_analysis.csv',index=False); D.to_csv(NEW_ROOT+'/map_analysis_maps.csv',index=False)
