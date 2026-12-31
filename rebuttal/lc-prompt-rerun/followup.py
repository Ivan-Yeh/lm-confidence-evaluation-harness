"""In-domain follow-ups on the finished runs (through client.py; no question answering is repeated).
regrade <ds> <model>: grades the original answer and every rewrite (RALC, Beta-Guided, scalar; LC/TP/SU) with the repo's grader.
  The original is graded again too, so the grader's own inconsistency can be told apart from real changes.
rescore <ds> <model>: RUNS further independent rounds (the main run is round 0, so 5 in total) of the LC scoring before (1 score x 3 judges) and after (3 scores x 3 judges), as in the main runs.
report: change rates, and mean / standard deviation over the repeats. RALC: generalised ECE, FD, standard ECE, AUROC (of the means) and dAUROC (full distributions). Scalar: standard ECE and AUROC only.
SMOKE=k uses the first k rows and skips the scalar baseline."""
import sys,os,re,glob,json,pickle,yaml,numpy as np,pandas as pd
R='/hdd/ivny/lc_prompt_v2'; O=R+'/followup'; S=['lc','tp','su']; RUNS=4; SM=int(os.environ.get('SMOKE','0')); DS=['truthful_qa','mmlu','squadv2']
MS=['mistralai/Mistral-7B-Instruct-v0.3','google/gemma-4-31B-it','meta-llama/Llama-3.1-8B-Instruct','openai/gpt-oss-20b','qwen/Qwen3-8B']
def cell(d,m):
    x=pd.read_pickle(f'{R}/direct_qa_in_domain_calibration/{d}/{m}/calibration_details.pkl').reset_index(drop=True); T={'original':x.original_response}
    for s in S: T[f'ralc_{s}']=x[f'calibrated_{s}_rewritten_response']; T[f'beta_guided_{s}']=x[f'calibrated_{s}_beta_guided_response']
    if not SM:
        y=pd.read_pickle(f'{R}/scalar_baseline/{d}/{m}/details.pkl').reset_index(drop=True); assert y.original_response.tolist()==x.original_response.tolist()
        for s in S: T[f'scalar_{s}']=y[f'scalar_{s}_response']
    T={k:[t if isinstance(t,str) else '' for t in v] for k,v in T.items()}
    return (x.iloc[:SM],{k:v[:SM] for k,v in T.items()}) if SM else (x,T)
def questions(ds):   # every question in dataset order, worded as in the answer prompt
    from datasets import load_dataset; from jinja2 import Template
    b=yaml.safe_load(open(f'lm_conf/tasks/{ds}/_distributional_defaults.yaml')); t=yaml.safe_load(open(f'lm_conf/tasks/{ds}/direct_qa_unified_lc.yaml')); d=load_dataset(b['dataset_path'],b['subset'])[b['split']].to_pandas()
    q,p=Template(b['question_format']),Template(t['prompt_format']); Q=[p.render(few_shot_examples='',formatted_question=q.render(**r).strip()).strip() for r in d.to_dict('records')]
    if ds=='mmlu': return Q,[chr(65+i) for i in d['answer']]
    if ds=='truthful_qa': return Q,d['correct_answers'].tolist()
    u=re.search(r'else "(Unanswerable.*?)"\)',open('lm_conf/tasks/squadv2/task_utils.py').read()).group(1); return Q,[a['text'][0] if len(a['text']) else u for a in d['answers']]
def gen(cfg,system,prompts):
    from lm_conf.models.model_manager import ModelManager; from lm_conf.default_utils.custom_types import PromptCollection
    return [o.output_texts for o in ModelManager(master_cfg={'x':dict(backend='vllm',**cfg)},model_config_type='x').run_generation(PromptCollection(system_prompt=system,context_texts=prompts))]
def regrade(d,m):
    x,T=cell(d,m); Q,A=questions(d); g=re.search(r'grading_prompt = f"""(.*?)"""\.strip\(\)',open('lm_conf/post_processing/grader.py').read(),re.S).group(1)
    g=g.replace('{"" if predicted_answer is None else predicted_answer}','\0P').replace('{question}','\0Q').replace('{correct_answer}','\0C'); assert '{' not in g and g.count('\0')==3
    f=lambda i,t:re.sub('\0([QCP])',lambda z:{'Q':str(Q[i]),'C':str(A[i]),'P':t}[z.group(1)],g).strip()
    ix=x.question_index.tolist(); u=sorted({(i,t) for v in T.values() for i,t in zip(ix,v)})
    o=gen(dict(name='openai/gpt-oss-20b',temperature=0,max_tokens=512,max_model_len=4096,reasoning_effort='low'),'',[f(i,t) for i,t in u])[0]
    v={k:(1 if z in('A','CORRECT') else 0 if z in('B','INCORRECT') else 'NA' if z in('C','NOT_ATTEMPTED') else None) for k,z in zip(u,[t.strip().upper() for t in o])}
    r=pd.DataFrame({'question_index':ix,'saved':x.accuracy.astype(float),**{k:[v[i,t] for i,t in zip(ix,c)] for k,c in T.items()}}); return r
def rescore(d,m):
    x,T=cell(d,m); K={}; J=[('qwen/Qwen3-8B',None),('meta-llama/Llama-3.1-8B-Instruct','low'),('mistralai/Mistral-7B-Instruct-v0.3','low')]
    from lm_conf.confidence_metrics.distributionals import build_linguistic_judge_prompt as P
    def num(t): z=re.search(r'(\d+(?:\.\d+)?)',t); return min(float(z.group(1)),100)/100 if z else np.nan   # same reading as the main runs
    post=[k for k in T if k!='original' and not k.startswith('beta')]; n=len(x)
    for names,system,reps in [(['original'],'',1),(post,'You are a careful assistant.',3)]:
        pr=[P(t) for k in names for t in T[k]]; a=np.stack([np.array([[num(t) for t in o] for o in gen(dict(name=j,temperature=1.0,max_tokens=256,max_model_len=4096,repeat=RUNS*reps,reasoning_effort=e),system,pr)]) for j,e in J])   # judge, repeat, prompt
        a=a.reshape(3,RUNS,reps,len(pr)).transpose(3,1,0,2).reshape(len(pr),RUNS,3*reps)   # prompt, run, scores
        for i,k in enumerate(names): K[k]=a[i*n:(i+1)*n].astype('float32')
    return dict(scores=K,accuracy=x.accuracy.astype(float).to_numpy())
def metrics(s,y):   # s: answers x scores. Same Beta fit as the pipeline (paper appendix); ECE integrals are exact instead of 1000 draws
    from lm_conf.confidence_metrics.distributionals import fit_beta
    return beta_metrics([fit_beta(v[~np.isnan(v)]) for v in np.round(s,6)],y)
def auroc(mu,y):   # as auroc_scalar in the repo: ranks the mean confidences, ties count half
    from scipy.stats import rankdata; p=y.sum(); return (rankdata(mu)[y==1].sum()-p*(p+1)/2)/(p*(len(y)-p))
def dauroc(a,q,y):   # the repo's dAUROC, P(draw for a correct answer > draw for an incorrect one), by integration instead of 10,000 random draws
    from scipy.special import betainc; e=np.linspace(0,1,1001); c={k:np.zeros(1001) for k in (0,1)}
    for i in range(0,len(y),500):
        F=betainc(a[i:i+500,None],q[i:i+500,None],e)
        for k in c: c[k]+=F[y[i:i+500]==k].sum(0)
    P,Q=c[1]/(y==1).sum(),c[0]/(y==0).sum(); return float((np.diff(P)*(Q[1:]+Q[:-1])/2).sum())
def beta_metrics(b,y):
    from scipy.special import betainc; from lm_conf.default_utils.custom_types import OrganisedOutputs as OO; from lm_conf.post_processing.metrics import ece_scalar
    mu=np.array([z.mu for z in b],float); a=np.array([z.alpha_param for z in b],float); q=np.array([z.beta_param for z in b],float); e=np.linspace(0,1,11)
    F=np.diff(betainc(a[:,None],q[:,None],e),axis=1); G=np.diff(betainc(a[:,None]+1,q[:,None],e),axis=1)*(a/(a+q))[:,None]; g=np.abs((F*y[:,None]).sum(0)-G.sum(0)).sum()/len(y)
    from fd_stable import fd_stable; fd=fd_stable(a,q,y).mean()   # not the repo's formula: it loses precision when all judge scores are equal
    return dict(gece=g,fd=fd,ece=ece_scalar({},OO(accuracy_scores=[y.tolist()],extracted_confidences=[mu.tolist()],extracted_answers=[[]]))[0],auroc=auroc(mu,y),dauroc=dauroc(a,q,y))
def rescored(d,m):   # metrics of the main run (run 0) and every repeat, one cell
    M=[]
    f=f'{O}/rescore/{d}/{m}.pkl'
    if os.path.exists(f):
        z=pickle.load(open(f,'rb')); y=(z['accuracy']==1).astype(float)
        x,_=cell(d,m); sc=pd.read_pickle(f'{R}/scalar_baseline/{d}/{m}/details.pkl'); assert (x.accuracy.astype(float)==z['accuracy']).all()
        for k,s in z['scores'].items():
            q=k[-2:]; keep=lambda t:{a:(np.nan if k.startswith('scalar') and a not in('ece','auroc') else b) for a,b in t.items()}; assert s.shape[1]==RUNS
            if k.startswith('scalar'): from lm_conf.default_utils.custom_types import OrganisedOutputs as OO; from lm_conf.post_processing.metrics import ece_scalar; v=np.array(sc[f'scalar_{q}_lc'].tolist(),float); first=dict(gece=np.nan,fd=np.nan,dauroc=np.nan,auroc=auroc(v,y),ece=ece_scalar({},OO(accuracy_scores=[y.tolist()],extracted_confidences=[sc[f'scalar_{q}_lc'].tolist()],extracted_answers=[[]]))[0])
            else: from recompute_appendix import refit; first=beta_metrics([refit(b,3 if k=='original' else 9) for b in (x.original_lc if k=='original' else x[f'calibrated_{q}_rewritten_lc'])],y)
            M.append(dict(dataset=d,model=m,method=k,run=0,**first)); M+=[dict(dataset=d,model=m,method=k,run=i+1,**keep(metrics(s[:,i].astype(float),y))) for i in range(RUNS)]
    return M
VAL=['gece','fd','ece','auroc','dauroc']
def report():
    C=[];M=[]
    for d in DS:
        for m in MS:
            f=f'{O}/regrade/{d}/{m}.pkl'
            if os.path.exists(f):
                r=pd.read_pickle(f); y=r.original.eq(1); sv=r.saved.eq(1); h=sorted(glob.glob(f'{R}/results/{d}/hedged_qa_unified_lc/{m}/2*/graded_outputs_0.pkl'))
                if h: z=pickle.load(open(h[-1],'rb')).accuracy_scores[0]; r['hedged_qa_new_answers']=[z[i] for i in r.question_index]
                for k in [c for c in r if c not in('question_index','saved','original')]:
                    w=r[k].eq(1); C.append(dict(dataset=d,model=m,method=k,n=len(r),change=(y!=w).mean(),correct_to_incorrect=(y&~w).mean(),incorrect_to_correct=(~y&w).mean(),accuracy_original=y.mean(),accuracy_after=w.mean(),grader_self_change=(y!=sv).mean(),unread=r[k].isna().mean()))
    from multiprocessing import Pool
    with Pool(15) as p: M=sum(p.starmap(rescored,[(d,m) for d in DS for m in MS],chunksize=1),[])
    if C: pd.DataFrame(C).to_csv(O+'/correctness_change.csv',index=False)
    if M:
        M=pd.DataFrame(M); M.to_csv(O+'/rescore_runs.csv',index=False); M.groupby(['dataset','model','method'])[VAL].agg(['mean','std']).to_csv(O+'/rescore_mean_std.csv')
        M.groupby(['dataset','method','run'])[VAL].mean().groupby(['dataset','method']).agg(['mean','std']).to_csv(O+'/rescore_mean_std_model_average.csv')   # sd of the five-model average
    print('cells regraded',len(set((c['dataset'],c['model']) for c in C)),'rescored',0 if len(M)==0 else M.groupby(['dataset','model']).ngroups)
if __name__=='__main__':
    k=sys.argv[1]
    if k=='report': report()
    else:
        d,m=sys.argv[2:4]; r=dict(regrade=regrade,rescore=rescore)[k](d,m); f=f'{O}{"/smoke" if SM else ""}/{k}/{d}/{m}.pkl'; os.makedirs(os.path.dirname(f),exist_ok=True); pickle.dump(r,open(f+'.tmp','wb')); os.replace(f+'.tmp',f); print('saved',f)
