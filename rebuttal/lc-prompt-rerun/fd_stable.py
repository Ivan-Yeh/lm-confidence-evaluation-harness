"""FD without the rounding error of the repo's formula. For y in {0,1}: KL(Beta(a+y,b+1-y)||Beta(a,b)) = g(a or b) - g(a+b), g(x)=psi(x+1)-ln x.
The repo's form subtracts log-Beta terms of size ~kappa (1e6-1e8 when all judge scores are equal) and multiplies what is left by kappa.
Run: recomputes FD for every saved result, old vs stable."""
import sys,os,numpy as np,pandas as pd,pickle; from scipy.special import psi,betaln
def g(x): x=np.asarray(x,float); big=x>50; s=np.where(big,x,51.); return np.where(big,1/(2*s)-1/(12*s**2)+1/(120*s**4),psi(x+1)-np.log(x))
def fd_stable(a,b,y): return np.maximum((a+b)*(g(np.where(y==1,a,b))-g(a+b)),0)
def fd_repo(a,q,y): p,r=a+y,q+1-y; return np.maximum(0,(a+q+1e-8)*(betaln(a,q)-betaln(p,r)+(p-a)*psi(p)+(r-q)*psi(r)-(p+r-a-q)*psi(p+r)))
def job(t):
    a,b,m=t; from common import run_dir,NEW_ROOT; d=pd.read_pickle(run_dir(NEW_ROOT,a,b,m)+'/calibration_details.pkl'); y=pd.to_numeric(d.accuracy,errors='coerce').fillna(0).to_numpy(float); r=[]
    for c in ['original_lc']+[f'calibrated_{s}_rewritten_lc' for s in('lc','tp','su')]+([f'calibrated_{s}_beta_guided_lc' for s in('lc','tp','su')] if a==b else []):
        A=np.array([z.alpha_param for z in d[c]],float); B=np.array([z.beta_param for z in d[c]],float); r.append(dict(train=a,test=b,model=m,col=c,repo=fd_repo(A,B,y).mean(),stable=fd_stable(A,B,y).mean(),narrow=(A+B>1e6).mean()))
    return r
if __name__=='__main__':
    sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'report')); from common import *; from concurrent.futures import ProcessPoolExecutor; import mpmath as mp; mp.mp.dps=60
    def exact(a,b,y): a,b=mp.mpf(a),mp.mpf(b); p,r=a+y,b+1-y; lb=lambda u,v:mp.loggamma(u)+mp.loggamma(v)-mp.loggamma(u+v); return float((a+b)*(lb(a,b)-lb(p,r)+(p-a)*mp.digamma(p)+(r-b)*mp.digamma(r)-(p+r-a-b)*mp.digamma(p+r)))
    print('mean  kappa  y | exact  stable  repo')
    for mu in (.66,.7,.75,.98):
        for k in (3,40,60,1e4,mu*(1-mu)/1e-8-1):
            for y in (0,1): v=(mu*k,(1-mu)*k); print(f'{mu:.2f} {k:12.0f} {y} | {exact(*v,y):8.4f} {float(fd_stable(*map(np.float64,v),y)):8.4f} {float(fd_repo(*map(np.float64,v),float(y))):8.4f}')
    with ProcessPoolExecutor(12) as ex: D=pd.DataFrame([x for r in ex.map(job,[(a,b,m) for a,b in PAIRS for m in MODELS]) for x in r])
    D.to_csv(NEW_ROOT+'/fd_stable.csv',index=False); pd.set_option('display.width',220); pd.set_option('display.max_rows',200)
    T=D.groupby(['test','train','col'])[['repo','stable','narrow']].mean().round(3); print(T.to_string())
