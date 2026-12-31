"""Run a repo module (or a script in this folder) on the CPU; every ModelManager.run_generation goes to the shared GPU queue.
HEAD_ROWS=k keeps the first k questions. PRIO orders the queue (lower first). Usage: client.py <module> <args...>"""
import sys,os,runpy,pickle,time,uuid,multiprocessing
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[os.getcwd(),HERE]; R='/hdd/ivny/lc_prompt_v2'; multiprocessing.cpu_count=lambda:9
MAP={'openai/gpt-oss-20b':'gpt-oss-20b','qwen/Qwen3-8B':'Qwen3-8B','meta-llama/Llama-3.1-8B-Instruct':'Llama-3.1-8B-Instruct','mistralai/Mistral-7B-Instruct-v0.3':'Mistral-7B-Instruct-v0.3'}
import transformers; tok=transformers.AutoTokenizer.from_pretrained; transformers.AutoTokenizer.from_pretrained=lambda n,*a,**k: tok('/hdd/ivny/hf/'+MAP[n] if n in MAP else n,*a,**k)
import lm_conf.models.model_manager as MM; from lm_conf.default_utils.custom_types import ModelOutputs
class Remote:
    def __init__(self,master_cfg,model_config_type='qa_model'): self.c=master_cfg[model_config_type]; self.tokenizer=None; assert self.c.get('backend')=='vllm' and self.c.get('name') in MAP,self.c
    def run_generation(self,pc):
        c=self.c; m=MAP[c.get('name')]; q=m.startswith('Qwen'); assert not(q and c.get('reasoning_effort')),'thinking not supported here'
        n=c.get('repeat',1) or 1; P=pc.context_texts; ix=sorted(range(len(P)),key=lambda i:P[i]); size=2000 if m.startswith('gpt') else 3000   # sorted: shared prefixes hit the cache
        if n>3: size=300 if n>=20 else 1500
        LP=n>3 and os.environ.get('LP')=='1'   # also return each sample's mean token log-probability
        smp=dict(temperature=c.get('temperature',1.0),max_tokens=c.get('max_tokens',256),stop=list(c.get('stop_sequences',[]) or []),n=n); job=uuid.uuid4().hex[:10]; os.makedirs(f'{R}/q/{m}',exist_ok=True); names=[]
        if n>1 and not smp['temperature']: raise ValueError('n>1 needs sampling')
        for k in range(0,len(ix),size):
            f=f"{os.environ.get('PRIO','5')}-{job}-{k//size:04d}.pkl"; names.append((f,ix[k:k+size]))
            pickle.dump(dict(system=pc.system_prompt,prompts=[P[i] for i in ix[k:k+size]],template={'enable_thinking':False} if q else {'reasoning_effort':c.get('reasoning_effort')},sampling=smp,**({'lp':1} if LP else {})),open(f'{R}/q/{m}/.{f}','wb')); os.replace(f'{R}/q/{m}/.{f}',f'{R}/q/{m}/{f}')
        out=[None]*len(P); print(f'queued {len(P)} prompts x{n} for {m} in {len(names)} chunks',flush=True)
        for f,ids in names:
            while not os.path.exists(f'{R}/res/{f}'): time.sleep(1)
            r=pickle.load(open(f'{R}/res/{f}','rb')); os.remove(f'{R}/res/{f}')
            if isinstance(r,dict): print('FATAL',r,flush=True); os._exit(4)
            assert len(r)==len(ids)
            for i,x in zip(ids,r): out[i]=x
        g=lambda t:(t.rsplit('assistantfinal',1)[-1] if not q and 'assistantfinal' in t else t).strip()   # same clean-up as the repo's vLLM wrappers
        if LP:
            assert all(isinstance(z,tuple) for x in out for z in x),'a server without lp support answered'
            return [ModelOutputs(context_texts=P,output_texts=[o[j][0] for o in out],output_tokens=[[] for _ in P],output_logprobs=[[] if o[j][1] is None else [o[j][1]] for o in out],top_k_tokens=[[] for _ in P]) for j in range(n)]
        return [ModelOutputs(context_texts=P,output_texts=[g(o[j]) for o in out],output_tokens=[[] for _ in P],output_logprobs=[[] for _ in P],top_k_tokens=[[] for _ in P]) for j in range(n)]
MM.ModelManager=Remote
import lm_conf.confidence_metrics.semantics as SEM, subprocess
class RemoteNLI:   # clustering fallback: all pairs of all unparsed questions go to the GPU in one request (nli_server.py on lab 1)
    H=os.environ['LAB1_HOST']; S=['ssh','-o','BatchMode=yes','-o','ControlPath='+os.environ['SSHDIR']+'/cm1']; W=R+'/srv/nli'
    def __init__(self):
        L=sys._getframe(1).f_locals; bad=[list(r) for i,r in enumerate(L['response_lists']) if L['_parse_semantic_ids'](L['llm_texts'][i] if i<len(L['llm_texts']) else '',len(r)) is None]
        P=list(dict.fromkeys((a,b) for r in bad for a in dict.fromkeys(r) for b in dict.fromkeys(r))); print(f'NLI fallback: {len(bad)} questions, {len(P)} pairs',flush=True); f=uuid.uuid4().hex[:10]+'.pkl'; t=f'{R}/stage/{f}'; os.makedirs(R+'/stage',exist_ok=True); pickle.dump(P,open(t,'wb'))
        subprocess.run(['rsync','-a','-e',' '.join(self.S),t,f'{self.H}:{self.W}/inbox/'],check=True)
        while subprocess.run(self.S+[self.H,f'test -f {self.W}/outbox/{f}'],stdin=subprocess.DEVNULL).returncode: time.sleep(3)
        subprocess.run(['rsync','-a','-e',' '.join(self.S),f'{self.H}:{self.W}/outbox/{f}',t],check=True); self.c=dict(zip(P,pickle.load(open(t,'rb')))); os.remove(t); assert len(self.c)==len(P); self.model=self.tokenizer=None
    def check_implication_batch(self,a,b,batch_size=0,max_length=256): return [self.c[x] for x in zip(a,b)]
SEM.EntailmentDeberta=RemoteNLI
if os.environ.get('HEAD_ROWS'):
    from lm_conf.default_utils.datasets_manager import DatasetsManager as DM
    get=DM.get_dataset; DM.get_dataset=lambda self: get(self).head(int(os.environ['HEAD_ROWS']))
if __name__=='__main__': 
    import glob; mod=sys.argv[1]; sys.argv=[mod]+sys.argv[2:]; A=dict(a.split('=',1) for a in sys.argv[1:] if '=' in a)
    if mod=='lm_conf' and 'cache_path' not in A:   # restarted job: reuse answers an earlier attempt already generated
        old=sorted(glob.glob(f"{R}/results/{A['dataset']}/{A['task']}/{A['qa_model.name']}/2*/filtered_outputs_0.pkl"))
        if old: sys.argv.append('cache_path='+os.path.dirname(old[-1])); print('reusing answers from',old[-1],flush=True)
    runpy.run_module(mod,run_name='__main__',alter_sys=True)
