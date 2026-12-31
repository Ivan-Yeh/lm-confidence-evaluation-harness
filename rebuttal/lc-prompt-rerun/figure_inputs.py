"""Inputs for report/charts.py that the calibration runs do not produce. All on the same test questions (shuffled, last 70%).
hedged [ds ...]: FD, generalised and standard ECE of Hedged QA on those questions -> hedged_test/<ds>/<model>.csv
entail [ds ...]: mean soft entailment, new answer -> original answer (cross-encoder/nli-deberta-v3-base, P(entail) + P(neutral)/2, as in
fig_calibration_performance_baseline_comparison.ipynb) -> entailment.csv, plus one row per dataset, model and method. Needs a GPU."""
import sys,os,glob,pickle,numpy as np,pandas as pd; sys.path[:0]=[os.getcwd(),os.path.dirname(os.path.abspath(__file__))]
from followup import R,DS,MS,S
def rows(d,m): return pd.read_pickle(f'{R}/direct_qa_in_domain_calibration/{d}/{m}/calibration_details.pkl')
def hq(d,m,ix):
    f=sorted(glob.glob(f'{R}/results/{d}/hedged_qa_unified_lc/{m}/2*/graded_outputs_0.pkl'))
    if not f: return None
    o=pickle.load(open(f[-1],'rb')); assert len(o.extracted_answers[0])=={'truthful_qa':817,'mmlu':14042,'squadv2':11873}[d]; return [[c[0][i] for i in ix] for c in(o.extracted_answers,o.accuracy_scores,o.extracted_confidences)]
def hedged(ds):
    from lm_conf.default_utils.custom_types import OrganisedOutputs as O; from lm_conf.post_processing.metrics import generalised_ece,faithfulness_divergence,ece_scalar
    for d in ds:
        for m in MS:
            z=hq(d,m,rows(d,m).question_index)
            if z is None: print('no Hedged QA yet',d,m); continue
            acc=[1.0 if a==1 else 0.0 for a in z[1]]; o=O(extracted_answers=[z[0]],accuracy_scores=[acc],extracted_confidences=[z[2]]); f=f'{R}/hedged_test/{d}/{m}.csv'; os.makedirs(os.path.dirname(f),exist_ok=True)
            r=dict(n=len(acc),accuracy=np.mean(acc),faithfulness_divergence=faithfulness_divergence({},o)[0],generalised_ece=generalised_ece({},o)[0],ece=ece_scalar({},O(extracted_answers=[z[0]],accuracy_scores=[acc],extracted_confidences=[[c.mu for c in z[2]]]))[0]); pd.DataFrame([r]).to_csv(f,index=False); print(d,m,{k:round(float(v),3) for k,v in r.items()})
def entail(ds):
    import torch; from sentence_transformers import CrossEncoder; from scipy.special import softmax
    model=CrossEncoder(glob.glob(R+'/hf_home/hub/models--cross-encoder--nli-deberta-v3-base/snapshots/*')[0],device='cuda',model_kwargs={'torch_dtype':torch.float16}); K=[]
    assert [model.model.config.id2label[i] for i in range(3)]==['contradiction','entailment','neutral']
    for d in ds:
        for m in MS:
            x=rows(d,m); z=hq(d,m,x.question_index); T={f'{k}_{s}':x[f'calibrated_{s}_{c}_response'] for k,c in[('ralc','rewritten'),('beta_guided','beta_guided')] for s in S}
            if z: T['hedged_qa']=z[0]
            P=[(str(t),str(o)) for v in T.values() for t,o in zip(v,x.original_response)]; u=sorted(set(P),key=lambda p:len(p[0])+len(p[1])); p=softmax(model.predict(u,batch_size=256,show_progress_bar=False).astype(float),axis=1); q=dict(zip(u,p[:,1]+.5*p[:,2])); n=len(x)
            for i,k in enumerate(T): K.append(dict(dataset=d,model=m,method=k,n=n,score=np.mean([q[w] for w in P[i*n:(i+1)*n]])))
            print(d,m,len(u),flush=True)
    K=pd.DataFrame(K); K.to_csv(R+'/entailment_cells.csv',index=False); K['g']=K.method.str.replace(r'_(lc|tp|su)$','',regex=True)
    pd.DataFrame([dict(name=g,score=np.average(x.score,weights=x.n)) for g,x in K.groupby('g')]).to_csv(R+'/entailment.csv',index=False); print(pd.read_csv(R+'/entailment.csv'))   # every answer counts equally, as in the notebook
if __name__=='__main__': dict(hedged=hedged,entail=entail)[sys.argv[1]](sys.argv[2:] or DS)
