"""Four more independent scoring rounds of the saved Hedged QA answers (test questions, 3 judges, same prompt and sampling as the main run = run 0).
split: writes the prompts in 3 parts; hedged_run.sh sends each part to each judge on a free GPU of any lab; collect: reads the scores; report: writes followup/hedged_runs.csv (5 runs x 15 cells)."""
import sys,os,re,pickle,numpy as np,pandas as pd; sys.path[:0]=['/hdd/ivny/lc_prompt_v2/repo',os.path.dirname(os.path.abspath(__file__))]
from followup import R,DS,MS,RUNS,metrics,beta_metrics; import figure_inputs as G
J=['Mistral-7B-Instruct-v0.3','Llama-3.1-8B-Instruct','Qwen3-8B']; O=R+'/followup/hedged_rescore'
def cells():
    for d in DS:
        for m in MS: ix=G.rows(d,m).question_index.tolist(); yield d,m,G.hq(d,m,ix)
def num(t): z=re.search(r'(\d+(?:\.\d+)?)',t); return min(float(z.group(1)),100)/100 if z else np.nan
def prompts():
    from lm_conf.confidence_metrics.distributionals import build_linguistic_judge_prompt as P
    C=[(d,m,[P(t if isinstance(t,str) else '') for t in z[0]]) for d,m,z in cells()]; pr=[p for c in C for p in c[2]]; return C,pr,sorted(range(len(pr)),key=lambda i:pr[i])   # sorted: shared prefixes hit the cache
def split():
    _,pr,ix=prompts(); [pickle.dump([pr[i] for i in ix[k::3]],open(f'{O}/in{k}.pkl','wb')) for k in range(3)]; print(len(pr),'answers')
def collect():
    C,pr,ix=prompts()
    for j in J:
        a=np.full((len(pr),RUNS),np.nan,'float32')
        for k in range(3):
            t=pickle.load(open(f'{O}/{j}.{k}.pkl','rb')); assert len(t)==len(ix[k::3])
            for i,x in zip(ix[k::3],t): a[i]=[num(c) for c in x]
        r={}; n=0
        for d,m,p in C: r[d,m]=a[n:n+len(p)]; n+=len(p)
        pickle.dump(r,open(f'{O}/{j}.pkl','wb')); print(j,a.shape,'unread %.5f'%np.isnan(a).mean(),flush=True)
def one(t):
    from recompute_appendix import refit
    d,m,z,s=t; y=np.array([1. if v==1 else 0. for v in z[1]]); assert s.shape==(len(y),RUNS,3)
    return [dict(dataset=d,model=m,run=0,**beta_metrics([refit(b,3) for b in z[2]],y))]+[dict(dataset=d,model=m,run=i+1,**metrics(s[:,i].astype(float),y)) for i in range(RUNS)]
def report():
    from multiprocessing import Pool; S=[pickle.load(open(f'{O}/{j}.pkl','rb')) for j in J]; T=[(d,m,z,np.stack([s[d,m] for s in S],-1)) for d,m,z in cells()]
    with Pool(15) as p: M=pd.DataFrame(sum(p.map(one,T,chunksize=1),[]))
    for d,m,z,s in T: print(d,m,'mean score run 0 %.4f, repeats'%np.mean([b.mu for b in z[2]]),np.nanmean(s,axis=(0,2)).round(4))
    M.to_csv(R+'/followup/hedged_runs.csv',index=False); print(M.groupby(['dataset','run'])[['gece','fd','ece','auroc']].mean().round(4).to_string())
if __name__=='__main__': os.makedirs(O,exist_ok=True); dict(split=split,collect=collect,report=report)[sys.argv[1]]()
