"""Scalar baseline, in-domain. Same calibrated means as RALC, but no distributions: hedges are the 5 lexicon entries with the
nearest MEAN, the rewrite prompt shows only their mean, and the rewrite's confidence is the plain mean of the judges' scores.
Metric: standard ECE (repo's ece_scalar, 10 equal-width bins). Args: <calibration_details.pkl> <out dir>"""
import sys,os,pickle,numpy as np,pandas as pd,calibration.utils as U
from lm_conf.models.model_manager import ModelManager
from lm_conf.default_utils.custom_types import PromptCollection,OrganisedOutputs
from lm_conf.post_processing.metrics import ece_scalar
src,out=sys.argv[1:3]; os.makedirs(out,exist_ok=True); d=pd.read_pickle(src).reset_index(drop=True); S=['lc','tp','su']
P=U.REWRITE_PROMPT
for a,b in [('confidence profiles (Beta Distributions)','confidence scores'),('Target hedging words with confidence profiles:','Target hedging words with confidence scores:')]: assert a in P; P=P.replace(a,b)
L=U.LEXICON; mean,word=L['mean'].to_numpy(),L['hedging_word'].tolist()
def hedges(t): return '; '.join(f'"{word[i]}": {mean[i]*100:.2f}%' for i in np.argsort(np.abs(mean-t),kind='stable')[:5])
f=out+'/rewrites.pkl'; T={s:[float(b.mu) for b in d[f'calibrated_{s}']] for s in S}
if not os.path.exists(f):
    ps=[P.format(response=r,hedges=hedges(t)) for s in S for r,t in zip(d.original_response,T[s])]
    m=ModelManager(master_cfg={'rewrite_model':dict(backend='vllm',name='openai/gpt-oss-20b',max_model_len=2048,temperature=1.0,max_tokens=512,reasoning_effort='low')},model_config_type='rewrite_model')
    o=m.run_generation(PromptCollection(system_prompt='You are a linguistic expert.',context_texts=ps))[0].output_texts; assert len(o)==len(ps)
    pickle.dump([x.strip().split('assistantfinal')[-1].strip() for x in o],open(f,'wb')); del m
w=pickle.load(open(f,'rb')); n=len(d); J=lambda name,re:dict(backend='vllm',name=name,max_model_len=4096,temperature=1.0,max_tokens=256,repeat=3,reasoning_effort=re)
E={'a':J('qwen/Qwen3-8B',None),'b':J('meta-llama/Llama-3.1-8B-Instruct','low'),'c':J('mistralai/Mistral-7B-Instruct-v0.3','low')}
c=U.estimate_linguistic_confidence(w,sum((T[s] for s in S),[]),E,list(E)); acc=[0.0 if a in ('',None) or a!=a else float(a) for a in d.accuracy]
ece=lambda x:ece_scalar({},OrganisedOutputs(accuracy_scores=[acc],extracted_confidences=[x],extracted_answers=[[]]))[0]
r=[('original_lc',ece([b.mu for b in d.original_lc]))]
for i,s in enumerate(S):
    d[f'scalar_{s}_response']=w[i*n:(i+1)*n]; d[f'scalar_{s}_lc']=[b.mu for b in c[i*n:(i+1)*n]]
    r+=[(f'original_{s}_signal',ece([b.mu for b in d[f'original_{s}']])),(f'calibrated_{s}_signal',ece(T[s])),(f'scalar_{s}_rewritten',ece(d[f'scalar_{s}_lc'].tolist())),(f'ralc_{s}_rewritten',ece([b.mu for b in d[f'calibrated_{s}_rewritten_lc']])),(f'beta_guided_{s}',ece([b.mu for b in d[f'calibrated_{s}_beta_guided_lc']]))]
d[['accuracy','original_response']+[c for c in d if c.startswith('scalar_')]].to_pickle(out+'/details.pkl'); pd.DataFrame(r,columns=['metric','standard_ece']).to_csv(out+'/standard_ece.csv',index=False); print(pd.DataFrame(r))
