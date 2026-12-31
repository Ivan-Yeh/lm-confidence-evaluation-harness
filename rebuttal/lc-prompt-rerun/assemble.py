"""CPU steps on lab 2. prep(): inputs for score_before. full(d,m): puts regenerated first 30% + saved 70% together as the signal
files the calibration code reads. seed(...): copies the saved TP/SU maps, hedges and rewrites so only LC is recomputed."""
import os,glob,pickle,shutil,numpy as np,pandas as pd,sys
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from lm_conf.confidence_metrics.distributionals import BetaDistribution as B
from lm_conf.default_utils.custom_types import OrganisedOutputs as O
OLD='/hdd/ivny'; R=OLD+'/lc_prompt_v2'; DS=['truthful_qa','mmlu','squadv2']; N=dict(truthful_qa=817,mmlu=14042,squadv2=11873); G='google/gemma-4-31B-it'
MS=['meta-llama/Llama-3.1-8B-Instruct','mistralai/Mistral-7B-Instruct-v0.3','openai/gpt-oss-20b','qwen/Qwen3-8B']; K0=lambda d:int(N[d]*.3); TR={'truthful_qa':'mmlu','mmlu':'truthful_qa','squadv2':'truthful_qa'}
def dump(x,p): os.makedirs(os.path.dirname(p),exist_ok=True); pickle.dump(x,open(p,'wb'))
acc=lambda v:0.0 if v in('',None) or v!=v else float(v)
def saved(d,m): return pd.read_pickle(f'{OLD}/direct_qa_cross_domain_calibration/{TR[d]}--{d}/{m}/calibration_details.pkl').reset_index(drop=True)
def indom(d,m): return pd.read_pickle(f'{OLD}/direct_qa_in_domain_calibration/{d}/{m}/calibration_details.pkl').reset_index(drop=True)
def gemma(d,s): p,=glob.glob(f'{OLD}/results/{d}/direct_qa_unified_{s}/{G}/*/graded_outputs_0.pkl'); return pickle.load(open(p,'rb'))
def prep():
    for d in DS:
        for m in MS:
            x,y=saved(d,m),indom(d,m); assert len(x)==N[d]-K0(d),(d,m,len(x)); assert len(y)==len(x)-1 and y.original_response.tolist()==x.original_response.tolist()[1:],(d,m)
            assert [acc(v) for v in y.accuracy]==[acc(v) for v in x.accuracy][1:] and all(a.mu==b.mu for a,b in zip(y.original_tp,x.original_tp[1:]))
            for t in DS:
                if t!=d: z=pd.read_pickle(f'{OLD}/direct_qa_cross_domain_calibration/{t}--{d}/{m}/calibration_details.pkl'); assert z.original_response.tolist()==x.original_response.tolist(),(t,d,m)
            dump([[r] for r in x.original_response],f'{R}/before/{d}/{m}/majority_cluster_responses.pkl')
        dump([[r] if r else [] for r in gemma(d,'lc').extracted_answers[0]],f'{R}/before/{d}/{G}/majority_cluster_responses.pkl')
    print('prep ok')
def gen(d,m): return sorted(os.path.dirname(p) for p in glob.glob(f'{R}/results/{d}/direct_qa_unified_tp/{m}/2*/graded_outputs_0.pkl'))[-1]
def su(c,n=20): a=max(len(c),1); b=max(n-len(c),1); return B(mu=a/(a+b),sigma=float(np.sqrt(a*b/((a+b)**2*(a+b+1)))))   # as distributional_semantic_uncertainty
def full(d,m):   # dataset order; first 30% = new samples (answers, grades, TP, SU), last 70% = saved
    lc=pickle.load(open(f'{R}/before/{d}/{m}/lc.pkl','rb'))
    if m==G:
        o={s:gemma(d,s) for s in['lc','tp','su']}; assert len(lc)==N[d]; o['lc'].extracted_confidences=[lc]
    else:
        x=saved(d,m); p=gen(d,m); g=pickle.load(open(p+'/graded_outputs_0.pkl','rb')); c=pickle.load(open(p+'/majority_cluster_responses.pkl','rb')); l3=pickle.load(open(f'{R}/before30/{d}/{m}/lc.pkl','rb')); k=K0(d)
        assert len(g.extracted_answers[0])==len(c)==len(l3)==len(g.extracted_confidences[0])==k and len(lc)==len(x)==N[d]-k; assert all((z[0] if z else '')==t for z,t in zip(c,g.extracted_answers[0]))
        a=[acc(v) for v in g.accuracy_scores[0]]+[acc(v) for v in x.accuracy]; r=[t if str(t or '').strip() else ' .' for t in g.extracted_answers[0]+x.original_response.tolist()]   # keep blank answers: dropping one shifts every row
        o={s:O(extracted_answers=[r],accuracy_scores=[a],extracted_confidences=[v]) for s,v in [('lc',l3+lc),('tp',g.extracted_confidences[0]+x.original_tp.tolist()),('su',[su(z) for z in c]+x.original_su.tolist())]}
    for s in o: dump(o[s],f'{R}/results/{d}/direct_qa_unified_{s}/{m}/9999-assembled/graded_outputs_0.pkl')
def seed(kind,name,m):   # kind in|cross ; name = d or a--t
    b=f'direct_qa_{"in" if kind=="in" else "cross"}_domain_calibration/{name}/{m}'; q=f'{OLD}/{b}'; w=f'{R}/{b}'; os.makedirs(w,exist_ok=True)
    if m==G and kind=='cross': return b
    for s in['tp','su']:
        if m==G:
            for f in['','_hedging_words','_rewrites','_beta_guided_rewrites']: shutil.copy(f'{q}/calibrated_{s}{f}.pkl',w)
        else:
            x=indom(name,m) if kind=='in' else pd.read_pickle(q+'/calibration_details.pkl'); c=x[f'calibrated_{s}'].tolist(); d=name.split('--')[-1]
            dump(([None]*(N[d]-len(c)) if kind=='in' else [])+c,f'{w}/calibrated_{s}.pkl'); dump(x[f'calibrated_{s}_hedging_words'].tolist(),f'{w}/calibrated_{s}_hedging_words.pkl'); dump(x[f'calibrated_{s}_rewritten_response'].tolist(),f'{w}/calibrated_{s}_rewrites.pkl')
            if kind=='in': dump(x[f'calibrated_{s}_beta_guided_response'].tolist(),f'{w}/calibrated_{s}_beta_guided_rewrites.pkl')
    return b
if __name__=='__main__':
    a=sys.argv[1:]; {'prep':prep,'full':full,'seed':seed}[a[0]](*a[1:])
