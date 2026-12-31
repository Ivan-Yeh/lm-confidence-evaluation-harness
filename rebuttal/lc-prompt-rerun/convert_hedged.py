"""Together batch outputs -> filtered_outputs_0.pkl (list of 20 ModelOutputs), the file lm_conf reads through cache_path.
Usage (repo root): python rebuttal/lc-prompt-rerun/convert_hedged.py <mmlu|squadv2|truthful_qa>
Checks that every prompt sent to Together equals the prompt the repo builds today for the same question index.
top_k_tokens are left empty (unused by the lc/tp/su signals)."""
import sys,os,json,pickle
sys.path.insert(0,os.getcwd())
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hydra import compose,initialize_config_dir
RAW='/hdd/ivny/together_batches/gemma-4-31B-it/'
def key(c): r,p=c.split('_',1); return int(r[1:]),int(p[1:])
def read_in(i): return {key(e['custom_id']):(e['body']['messages'][0]['content'],e['body']['messages'][1]['content']) for e in map(json.loads,open(f'{RAW}{i}.input.jsonl')) }
def read_out(i):
    from lm_conf.models.together_ai_batch import TogetherAIBatch as T
    t=T.__new__(T); o={}; bad=0; fin=Counter()
    for l in open(f'{RAW}{i}.output.jsonl'):
        if not l.strip(): continue
        e=json.loads(l)
        try: c=e['response']['body']['choices'][0]
        except Exception: bad+=1; continue
        fin[c.get('finish_reason')]+=1; tk,lp,_=t._parse_logprobs(c.get('logprobs') or {}); o[key(e['custom_id'])]=((c['message'].get('content') or '').strip(),tk,lp)
    return o,bad,fin
if __name__=='__main__':
    ds=sys.argv[1]; from lm_conf import __main__ as m; m._auto_import_modules()
    from lm_conf.default_utils.registry import PROMPT_FORMATTER; from lm_conf.default_utils.datasets_manager import DatasetsManager; from lm_conf.default_utils.custom_types import ModelOutputs
    with initialize_config_dir(config_dir=os.path.abspath(f'lm_conf/tasks/{ds}'),version_base=None): cfg=compose(config_name='hedged_qa_unified_lc',overrides=['limit=null'])
    P=PROMPT_FORMATTER[cfg.prompt_formatter](cfg,DatasetsManager(cfg)); N=len(P.context_texts); print(ds,'questions',N)
    man=[x for x in json.load(open(RAW+'manifest.json')) if x['input_name'].startswith(ds+'_batch')]
    with ProcessPoolExecutor(6) as ex:
        I=list(ex.map(read_in,[x['id'] for x in man]))
        # a file belongs to the hedged run if its prompts are the ones the hedged task builds
        same=[sum(v[1].strip()==P.context_texts[k[1]].strip() for k,v in d.items())/len(d) for d in I]; print('share of prompts equal to hedged task, per file:',Counter(round(s,3) for s in same))
        use=[x['id'] for x,s in zip(man,same) if s>.5]; R=list(ex.map(read_out,use))
    A={}; dup=0
    for o,_,_ in R: dup+=len(A.keys()&o.keys()); A.update(o)
    print('hedged files',len(use),'answers',len(A),'expected',N*20,'duplicate ids',dup,'errors',sum(b for _,b,_ in R),'finish',sum((f for _,_,f in R),Counter()),'empty',sum(not v[0] for v in A.values()),'no logprobs',sum(not v[2] for v in A.values()))
    assert dup==0 and len(A)>=.99*N*20 and min(s for s in same if s>.5)==1.0
    out=[]
    for r in range(20):
        g=[A.get((r,p),('',[],[])) for p in range(N)]; out.append(ModelOutputs(context_texts=P.context_texts,output_texts=[x[0] for x in g],output_tokens=[x[1] for x in g],output_logprobs=[x[2] for x in g],top_k_tokens=[]))
    d=f'/hdd/ivny/lc_prompt_v2/gemma_cache/hedged/{ds}'; os.makedirs(d,exist_ok=True); pickle.dump(out,open(d+'/filtered_outputs_0.pkl.tmp','wb')); os.replace(d+'/filtered_outputs_0.pkl.tmp',d+'/filtered_outputs_0.pkl'); print('saved',d,'| example:',P.questions[0][:80].replace('\n',' '),'->',out[0].output_texts[0][:100])
