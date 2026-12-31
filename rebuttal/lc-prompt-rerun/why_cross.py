"""Why does cross-domain calibration sometimes beat in-domain? (through client.py; same retrieval, rewrite prompt and judges as the main runs)
shift <ds> <model>: in-domain targets moved by a fixed amount (kappa kept), then rewritten and re-scored. Tests whether FD rewards underconfidence.
correct <train ds> <model>: learns "target confidence -> confidence of the rewrite" on the TRAINING 30% only, inverts it so that rewrites land on
  their target, then redoes the rewrites for all three test sets. Tests whether the advantage comes from errors that cancel out.
again - <model>: RUNS more scoring rounds of the two cross-domain cells that beat in-domain on gECE.
Uses N test questions per model and dataset (all if fewer), the same ones in every condition. SMOKE=1: tiny run."""
import sys,os,pickle,numpy as np,pandas as pd
import calibration.utils as U
from multiprocessing import Pool
from lm_conf.confidence_metrics.distributionals import BetaDistribution as B, build_linguistic_judge_prompt as JP
from followup import gen,R,DS,S,RUNS
import re
SM=os.environ.get('SMOKE')=='1'; N=20 if SM else 1000; O=R+'/why_cross'+('/smoke' if SM else ''); SHIFTS=[-.3,-.2,-.1,.1]
def details(a,b,m): return pd.read_pickle(f'{R}/direct_qa_in_domain_calibration/{b}/{m}/calibration_details.pkl' if a==b else f'{R}/direct_qa_cross_domain_calibration/{a}--{b}/{m}/calibration_details.pkl')
def sample(b,m):   # question indices shared by the in-domain and cross-domain test sets
    q=np.sort(details(b,b,m).question_index.to_numpy()); return q if len(q)<=N else np.random.default_rng(42).choice(q,N,replace=False)
def move(b,mu):    # same concentration, new mean
    mu=float(np.clip(mu,.02,.98)); return B(mu=mu,sigma=float(np.sqrt(mu*(1-mu)/(b.alpha_param+b.beta_param+1))))
def rewrite(resp,tg):
    with Pool(6) as p: h=p.map(U.obtain_hedging_words,tg,chunksize=64)
    o=gen(dict(name='openai/gpt-oss-20b',max_model_len=5000,temperature=1.0,max_tokens=512,reasoning_effort='low'),'You are a linguistic expert.',[U.REWRITE_PROMPT.format(response=r,hedges=U.format_hedges_for_prompt(x or [])) for r,x in zip(resp,h)])[0]
    return [t.strip().split('assistantfinal')[-1].strip() for t in o]
def score(T,reps=3):   # answers x scores
    num=lambda t:(lambda z:min(float(z.group(1)),100)/100 if z else np.nan)(re.search(r'(\d+(?:\.\d+)?)',t)); pr=[JP(t) for t in T]; a=[]
    for j,e in [('qwen/Qwen3-8B',None),('meta-llama/Llama-3.1-8B-Instruct','low'),('mistralai/Mistral-7B-Instruct-v0.3','low')]: a+=[[num(t) for t in o] for o in gen(dict(name=j,temperature=1.0,max_tokens=256,max_model_len=4096,repeat=reps,reasoning_effort=e),'You are a careful assistant.',pr)]
    return np.array(a).T.astype('float32')
def run(C):   # C: list of (key dict, question_index, responses, targets, accuracy)
    T=rewrite(sum((c[2] for c in C),[]),sum((c[3] for c in C),[])); s=score(T); i=0; out=[]
    for k,q,r,t,y in C: n=len(r); out.append(dict(**k,question_index=np.array(q),target=np.array([float(b.mu) for b in t]),accuracy=np.array(y,float),scores=s[i:i+n],rewrites=T[i:i+n])); i+=n
    return out
def cells(a,b,m,f):
    d=details(a,b,m).set_index('question_index').loc[sample(b,m)]; return [(dict(train=a,test=b,model=m,signal=s),d.index.tolist(),d.original_response.tolist(),[f(x) for x in d[f'calibrated_{s}']],d.accuracy.astype(float).tolist()) for s in S]
def shift(d,m): return run([({**c[0],'shift':z},*c[1:]) for z in SHIFTS for c in cells(d,d,m,lambda x,z=z:move(x,float(x.mu)+z))])
def train_rows(a,m):   # first 30% after the seed-42 shuffle, as in the pipeline
    import glob; g=[pickle.load(open(sorted(glob.glob(f'{R}/results/{a}/direct_qa_unified_{s}/{m}/*/graded_outputs_0.pkl'),key=lambda f:os.path.getmtime(os.path.dirname(f)))[-1],'rb')) for s in S]
    d=pd.DataFrame(dict(r=g[0].extracted_answers[0],**{s:x.extracted_confidences[0] for s,x in zip(S,g)})); d['q']=range(len(d)); d=d.sample(frac=1,random_state=42).iloc[:int(.3*len(d))]
    assert not set(d.q)&set(details(a,a,m).question_index); return d[d.r.map(lambda t:isinstance(t,str) and bool(t.strip()))].reset_index(drop=True)
def correct(a,m):
    from sklearn.isotonic import IsotonicRegression
    d=train_rows(a,m); g=np.random.default_rng(42); ix=np.resize(g.permutation(len(d)),N); mu=g.uniform(.02,.98,N); sg=g.integers(0,3,N)
    c=run([(dict(train=a,test='(training questions)',model=m,signal='mixed'),d.q[ix].tolist(),d.r[ix].tolist(),[move(d[S[k]][i],u) for i,k,u in zip(ix,sg,mu)],[np.nan]*N)])[0]
    z=np.nanmean(c['scores'],1); ok=~np.isnan(z); x=np.linspace(.02,.98,97); y=IsotonicRegression(out_of_bounds='clip').fit(c['target'][ok],z[ok]).predict(x); y=np.convolve(np.pad(y,4,mode='edge'),np.ones(9)/9,'valid')+np.arange(97)*1e-6   # smooth, strictly increasing
    c['curve']=(x,y); f=lambda b:move(b,np.interp(float(b.mu),y,x))
    return [c]+run([k for b in DS for k in cells(a,b,m,f)])
def again(_,m):
    out=[]; C=[('squadv2','truthful_qa','tp'),('truthful_qa','squadv2','su')]; X=[details(a,b,m) for a,b,_ in C]
    if SM: X=[x.head(N) for x in X]
    s=score([t if isinstance(t,str) else '' for (a,b,g),x in zip(C,X) for t in x[f'calibrated_{g}_rewritten_response']],3*RUNS); i=0
    for (a,b,g),x in zip(C,X): out.append(dict(train=a,test=b,model=m,signal=g,question_index=x.question_index.to_numpy(),accuracy=x.accuracy.astype(float).to_numpy(),scores=np.stack([s[i:i+len(x)][:,[j*3*RUNS+r*3+k for j in range(3) for k in range(3)]] for r in range(RUNS)],1))); i+=len(x)
    return out
if __name__=='__main__':
    k,d,m=sys.argv[1:4]; r=dict(shift=shift,correct=correct,again=again)[k](d,m); f=f'{O}/{k}/{d}/{m}.pkl'; os.makedirs(os.path.dirname(f),exist_ok=True); pickle.dump(r,open(f+'.tmp','wb')); os.replace(f+'.tmp',f); print('saved',f)
