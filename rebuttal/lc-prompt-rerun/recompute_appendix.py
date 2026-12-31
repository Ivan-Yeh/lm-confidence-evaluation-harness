"""CPU only, no new rewrites or scores. Re-estimates every saved Beta distribution with the paper's appendix rules (fit_beta: unbiased variance,
concentration within [0.01, 1000], a single observation gets 0.01) and recomputes all metrics into <root>/appendix, same layout as the runs.
Saved are mean and population SD, so var = sd^2 * T/(T-1). T: 3 scores for original LC and Hedged QA, 9 for rewrites, the cluster size for TP
(= alpha of SU, which shares the clusters). SU itself is count-based and unchanged. Calibrated signals: new mean, concentration of the signal."""
import sys,os,numpy as np,pandas as pd; sys.path[:0]=[os.getcwd(),os.path.dirname(os.path.abspath(__file__))]
from multiprocessing import Pool; from followup import R,DS,MS,S,auroc,dauroc; import figure_inputs as G
from lm_conf.confidence_metrics.distributionals import BetaDistribution as B,moment_kappa; from fd_stable import fd_stable,fd_repo; from scipy.special import betainc; from lm_conf.post_processing.metrics import ece_scalar; from lm_conf.default_utils.custom_types import OrganisedOutputs as OO
O=R+'/appendix'
def refit(z,T):
    m=float(z.mu); m=1. if m>1-2e-6 else 0. if m<2e-6 else m; v=0. if z.sigma<1.01e-4 else float(z.sigma)**2*T/max(T-1,1); return B.from_mean_kappa(m,moment_kappa(m,v,T))
def gece(a,b,y): e=np.linspace(0,1,11); F=np.diff(betainc(a[:,None],b[:,None],e),axis=1); H=np.diff(betainc(a[:,None]+1,b[:,None],e),axis=1)*(a/(a+b))[:,None]; return np.abs((F*y[:,None]).sum(0)-H.sum(0)).sum()/len(y)
def ab(L): return np.array([z.alpha_param for z in L],float),np.array([z.beta_param for z in L],float)
def metrics(L,y):
    a,b=ab(L); mu=np.array([float(z.mu) for z in L]); f=fd_stable(a,b,y).mean(); assert abs(f-fd_repo(a,b,y).mean())<1e-4,(f,fd_repo(a,b,y).mean())
    return dict(generalised_ECE=gece(a,b,y),faithfulness_divergence=f,ece_mean=ece_scalar({},OO(accuracy_scores=[y.tolist()],extracted_confidences=[mu.tolist()],extracted_answers=[[]]))[0],dAUROC=dauroc(a,b,y),auroc_mean=auroc(mu,y))
def cell(t):
    a,b,m=t; p=f'direct_qa_in_domain_calibration/{b}/{m}' if a==b else f'direct_qa_cross_domain_calibration/{a}--{b}/{m}'; x=pd.read_pickle(f'{R}/{p}/calibration_details.pkl').reset_index(drop=True); y=pd.to_numeric(x.accuracy,errors='coerce').fillna(0).to_numpy(float)
    P=pd.read_csv(f'{R}/{p}/calibration_performance.csv',index_col='metric').value.astype(float); T=[int(round(z.alpha_param)) for z in x.original_su]; assert min(T)>=1 and max(T)<=20
    n={'original_lc':[refit(z,3) for z in x.original_lc],'original_tp':[refit(z,k) for z,k in zip(x.original_tp,T)],'original_su':list(x.original_su)}
    for s in S: n[f'calibrated_{s}']=[B.from_mean_kappa(float(c.mu),o.alpha_param+o.beta_param) for c,o in zip(x[f'calibrated_{s}'],n[f'original_{s}'])]
    for c in x.columns:
        if c.endswith('_rewritten_lc') or c.endswith('_beta_guided_lc'): n[c]=[refit(z,9) for z in x[c]]
    r=[]; cap=[]
    for c,L in n.items():
        q=metrics(L,y); x[c]=L; r+=[(f'{c}_{k}',v) for k,v in q.items()]; A,E=ab(L); cap.append(dict(train=a,test=b,model=m,col=c,at_max=(A+E>=999.9).mean(),at_min=(A+E<=.0101).mean(),**{'d_'+k:v-P[f'{c}_{k}'] for k,v in q.items()}))
    assert {k for k,_ in r}==set(P.index),set(P.index)^{k for k,_ in r}
    os.makedirs(f'{O}/{p}',exist_ok=True); pd.DataFrame(r,columns=['metric','value']).to_csv(f'{O}/{p}/calibration_performance.csv',index=False); x.to_pickle(f'{O}/{p}/calibration_details.pkl'); x[['accuracy','question_index']+list(n)].to_csv(f'{O}/{p}/calibration_details.csv',index=False)
    H=None
    if a==b:
        z=G.hq(b,m,x.question_index); yh=np.array([1. if v==1 else 0. for v in z[1]]); q=metrics([refit(v,3) for v in z[2]],yh); H=dict(n=len(yh),accuracy=yh.mean(),faithfulness_divergence=q['faithfulness_divergence'],generalised_ece=q['generalised_ECE'],ece=q['ece_mean'],auroc=q['auroc_mean'],dauroc=q['dAUROC']); os.makedirs(f'{O}/hedged_test/{b}/{os.path.dirname(m)}',exist_ok=True); pd.DataFrame([H]).to_csv(f'{O}/hedged_test/{b}/{m}.csv',index=False)
    return cap
if __name__=='__main__':
    with Pool(15) as p: C=pd.DataFrame(sum(p.map(cell,[(a,b,m) for a in DS for b in DS for m in MS],chunksize=1),[]))
    C.to_csv(O+'/changes.csv',index=False); os.path.exists(O+'/scalar_baseline') or os.symlink(R+'/scalar_baseline',O+'/scalar_baseline'); C['k']=C.col.str.replace('_(lc|tp|su)(?=_|$)','',regex=True,n=1)+'|'+C.col.str.extract('_(lc|tp|su)',expand=False)
    pd.set_option('display.width',220); print(C.groupby('k')[[c for c in C if c.startswith(('at_','d_'))]].mean().round(4).to_string()); print('largest change in mean-only metrics',C.d_ece_mean.abs().max(),C.d_auroc_mean.abs().max())
