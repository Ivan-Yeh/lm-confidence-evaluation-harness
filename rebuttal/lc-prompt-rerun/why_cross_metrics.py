"""CPU only. Cross-domain vs in-domain on shared test questions: gECE, FD, Brier and log loss of the mean confidence, with paired
bootstrap intervals over questions (five-model average). Also checks numerically which constant confidence minimises FD."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'report'))
from common import *
from scipy.special import betaln,digamma,betainc; from concurrent.futures import ProcessPoolExecutor
def fd(a,b,y): p,q=a+y,b+1-y; return (a+b)*(betaln(a,b)-betaln(p,q)+(p-a)*digamma(p)+(q-b)*digamma(q)+(a-p+b-q)*digamma(p+q))
def pre(a,b,y):
    e=np.linspace(0,1,11); F=np.diff(betainc(a[:,None],b[:,None],e),axis=1); G=np.diff(betainc(a[:,None]+1,b[:,None],e),axis=1)*(a/(a+b))[:,None]
    mu=a/(a+b); c=mu.clip(.01,.99); return F*y[:,None]-G, np.c_[np.maximum(fd(a,b,y),0),(mu-y)**2,-(y*np.log(c)+(1-y)*np.log(1-c))]
def job(t):
    a,b,m,s=t; r=[]
    for tr in (a,b):
        d=pd.read_pickle(run_dir(NEW_ROOT,tr,b,m)+'/calibration_details.pkl').set_index('question_index').sort_index(); r.append(d)
    ix=r[0].index.intersection(r[1].index); X=[]
    for d in r:
        d=d.loc[ix]; c=d[f'calibrated_{s}_rewritten_lc']; X.append(pre(np.array([z.alpha_param for z in c]),np.array([z.beta_param for z in c]),d.accuracy.astype(float).to_numpy()))
    f=lambda i:[np.r_[abs(g[i].mean(0)).sum(),h[i].mean(0)] for g,h in X]; n=len(ix); g=np.random.default_rng(42)
    pt=f(np.arange(n)); bs=np.array([np.subtract(*f(g.integers(0,n,n))) for _ in range(500)]); return t,pt,bs
if __name__=='__main__':
    T=[(a,b,m,s) for a,b in PAIRS if a!=b for s in SIGNALS for m in MODELS]
    with ProcessPoolExecutor(14) as ex: Z={t:(p,b) for t,p,b in ex.map(job,T)}
    K=['gECE','FD','Brier','logloss']; rows=[]
    for a,b in PAIRS:
        if a==b: continue
        for s in SIGNALS:
            p=np.mean([Z[a,b,m,s][0] for m in MODELS],0); bs=np.mean([Z[a,b,m,s][1] for m in MODELS],0); lo,hi=np.percentile(bs,[2.5,97.5],axis=0)
            rows.append(dict(pair=f'{a}->{b}',signal=s,**{f'{k}':f'{p[0][i]:.3f}/{p[1][i]:.3f} [{lo[i]:+.3f},{hi[i]:+.3f}]'+('  CROSS BETTER' if hi[i]<0 else ' (n.s.)' if lo[i]<=0<=hi[i] else '') for i,k in enumerate(K)}))
    D=pd.DataFrame(rows); D.to_csv(NEW_ROOT+'/why_cross_metrics.csv',index=False); pd.set_option('display.width',260,'display.max_colwidth',60); print('cross/in-domain [95% interval of the difference]'); print(D.to_string(index=False))
    x=np.linspace(.02,.98,961)
    for acc in (.717,.568,.493): print('accuracy',acc,'| FD-minimising constant confidence:',{k:round(float(x[np.argmin(acc*fd(x*k,(1-x)*k,1)+(1-acc)*fd(x*k,(1-x)*k,0))]),3) for k in (5,10,50,200,1000)},'| large-kappa formula',round(float(1/(1+np.sqrt((1-acc)/acc))),3))
