"""Rerun rewrite + judge scoring for the cells where cross-domain beats in-domain.

Inputs are the saved calibration_details.pkl files (answers, grades, calibrated targets, hedges).
Cells: every anomalous cross-domain cell, its in-domain partner, and (for the in-domain cells that
were saved with hist_bin) an in-domain Platt variant, 'platt:<ds>'. All cells of one test set use the
same questions. Models and prompts are those of calibration/cross_domain_calibration.py.
Usage: rerun.py <n questions per cell> <out dir>
"""
import sys,os,glob,pickle,time
ROOT='/home/ivan/lm-confidence-evaluation-harness'; sys.path.insert(0,ROOT); os.chdir(ROOT)
import numpy as np,pandas as pd
from multiprocessing import Pool
from calibration.utils import *
from calibration.utils import _rebuild_with_consistent_sigma
from lm_conf.models.model_manager import ModelManager
from lm_conf.default_utils.custom_types import PromptCollection
B='/hdd/ivny/direct_qa_{}_domain_calibration/{}/*/{}/calibration_details.pkl'
HIST={('mmlu','gpt-oss-20b'),('squadv2','gpt-oss-20b'),('squadv2','Qwen3-8B'),('squadv2','Mistral-7B-Instruct-v0.3')}
OTHER={'mmlu':'squadv2','squadv2':'mmlu'}
def load(tr,te,m):
    if tr==te: return pd.read_pickle(glob.glob(B.format('in',te,m))[0])
    return pd.read_pickle(glob.glob(B.format('cross',f'{tr}--{te}',m))[0]).iloc[1:].reset_index(drop=True)
def ab(v): return np.array([x.alpha_param for x in v]),np.array([x.beta_param for x in v])
def mean(v): a,b=ab(v); return a/(a+b)
def build(n):
    an=pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)),'anomalies.csv'))
    cells=sorted({(r.train,r.test,r.model,r.signal) for r in an.itertuples()}|{(r.test,r.test,r.model,r.signal) for r in an.itertuples()})
    cells+=[('platt:'+te,te,m,s) for tr,te,m,s in cells if tr==te and (te,m) in HIST]
    out=[];cache={}
    for tr,te,m,s in cells:
        get=lambda a,b:cache.setdefault((a,b,m),None) if cache.get((a,b,m)) is not None else cache.__setitem__((a,b,m),load(a,b,m)) or cache[(a,b,m)]
        base=get(te,te); platt=tr.startswith('platt:'); d=base if platt else get(tr,te)
        assert len(d)==len(base) and (d.original_response.fillna('').values==base.original_response.fillna('').values).all() and (d.accuracy.values==base.accuracy.values).all()
        idx=np.sort(np.random.default_rng(42).choice(len(d),min(n,len(d)),replace=False)); q=d.iloc[idx]
        if platt:  # map fitted on the whole of <te>, recovered from the saved te->other cell
            o=get(te,OTHER[te]); x=mean(o[f'original_{s}']); p=mean(o[f'calibrated_{s}']); w,b=np.polyfit(x,np.log(p/(1-p)),1)
            assert np.abs(w*x+b-np.log(p/(1-p))).max()<1e-6
            t=[_rebuild_with_consistent_sigma(float(1/(1+np.exp(-(w*c.mu+b)))),c) for c in q[f'original_{s}']]; h=None
        else: t=q[f'calibrated_{s}'].tolist(); h=q[f'calibrated_{s}_hedging_words'].tolist()
        out.append(pd.DataFrame(dict(train=tr,test=te,model=m,signal=s,row=idx,y=q.accuracy.values,response=q.original_response.values,original_lc=q.original_lc.values,target=t,hedges=h if h else [None]*len(q),
            old_text=None if platt else q[f'calibrated_{s}_rewritten_response'].values,old_lc=None if platt else q[f'calibrated_{s}_rewritten_lc'].values)))
    d=pd.concat(out,ignore_index=True); need=d.hedges.isna()
    with Pool(12) as p: hh=p.map(obtain_hedging_words,d.target[need],chunksize=16)
    for i,v in zip(d.index[need],hh): d.at[i,'hedges']=v
    return d
HUBS=['/hdd/.cache/huggingface/hub','/mnt/hdd_1/share/huggingface/hub']
def local(n):
    """Path of a complete local copy (config and every weight shard present), so no hub access is needed."""
    import json
    for h in HUBS:
        r=f"{h}/models--{n.replace('/','--')}"
        try:
            s=f"{r}/snapshots/{open(r+'/refs/main').read().strip()}"; json.load(open(s+'/config.json'))
            if all(os.path.exists(f'{s}/{x}') for x in set(json.load(open(s+'/model.safetensors.index.json'))['weight_map'].values())): return s
        except OSError: pass
    raise FileNotFoundError(n)
def cfg(name,mt,rep,eff): return dict(backend='vllm',name=local(name),max_model_len=2048,temperature=1.0,max_tokens=mt,repeat=rep,reasoning_effort=eff)
if __name__=='__main__':
    n,out=int(sys.argv[1]),sys.argv[2]; os.makedirs(out,exist_ok=True); f=lambda x:os.path.join(out,x); t0=time.time()
    lap=lambda s:print(f'[TIME] {s} {time.time()-t0:.0f}s',flush=True)
    if os.path.exists(f('inputs.pkl')): d=pd.read_pickle(f('inputs.pkl'))
    else: d=build(n); d.to_pickle(f('inputs.pkl'))
    print('rows',len(d),'cells',len(d.drop_duplicates(['train','test','model','signal'])),flush=True); lap('inputs')
    if '--build-only' in sys.argv: sys.exit()
    if os.path.exists(f('rewrites.pkl')): rw=pickle.load(open(f('rewrites.pkl'),'rb'))
    else:
        P=[REWRITE_PROMPT.format(response=r,hedges=format_hedges_for_prompt(h or [])) for r,h in zip(d.response,d.hedges)]
        o=ModelManager(master_cfg={'r':cfg('openai/gpt-oss-20b',512,1,'low')},model_config_type='r').run_generation(PromptCollection(system_prompt='You are a linguistic expert.',context_texts=P))[0].output_texts
        assert len(o)==len(d); rw=[x.strip().split('assistantfinal')[-1].strip() for x in o]; pickle.dump(rw,open(f('rewrites.pkl'),'wb'))
    lap('rewrite'); d['new_text']=rw
    E={'a':cfg('Qwen/Qwen3-8B',256,3,None),'b':cfg('meta-llama/Llama-3.1-8B-Instruct',256,3,'low'),'c':cfg('mistralai/Mistral-7B-Instruct-v0.3',256,3,'low')}
    d['new_lc']=estimate_linguistic_confidence(rw,d.target.tolist(),E,list(E)); d.to_pickle(f('results.pkl')); lap('judges')
