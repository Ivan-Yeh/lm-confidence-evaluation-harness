"""Direct Beta-Guided, five fresh end-to-end runs without question answering: rewrite the saved original answers from the calibrated Beta
distributions (paper appendix rules, <root>/appendix), then score every rewrite (3 judges x 3). In-domain test questions, LC/TP/SU, 5 models.
run: dispatches to every empty GPU of labs 0-3 except lab 0's 48 GB card; resumable. report: writes followup/beta_runs.csv."""
import sys,os,re,time,pickle,threading,subprocess,random,numpy as np,pandas as pd; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=['/hdd/ivny/lc_prompt_v2/repo',H]
from followup import R,DS,MS,S,metrics
O=R+'/followup/beta_rerun'; K=os.environ.get('SSHDIR',''); RUNS=5; PARTS=48; G='gpt-oss-20b'; J=['Qwen3-8B','Llama-3.1-8B-Instruct','Mistral-7B-Instruct-v0.3']; [os.makedirs(f'{O}/{d}',exist_ok=True) for d in('in','rw','sc')]
SLOT=[(3,0),(3,1),(3,2),(3,3),(2,0),(0,3),(0,1),(0,2),(1,0),(1,1),(1,2),(1,3),(2,1)]
def prompt():   # the pipeline's own text, read from its source
    return re.search(r'BETA_GUIDED_PROMPT = """(.*?)"""',open('/hdd/ivny/lc_prompt_v2/repo/calibration/in_domain_calibration.py').read(),re.S).group(1)
def rows():
    P=prompt()
    for d in DS:
        for m in MS:
            x=pd.read_pickle(f'{R}/appendix/direct_qa_in_domain_calibration/{d}/{m}/calibration_details.pkl')
            for s in S: yield d,m,s,x,[P.format(response=r,alpha=float(c.alpha_param),beta=float(c.beta_param)) for r,c in zip(x.original_response,x[f'calibrated_{s}'])]
def put(f,v): pickle.dump(v,open(f+'.tmp','wb')); os.replace(f+'.tmp',f)
L=threading.Lock(); busy=set(); on={}; stop=False
def log(*a): print(time.strftime('%T'),*a,flush=True)
def out(m,k): return f'{O}/rw/{k}.pkl' if m==G else f'{O}/sc/{m}.{k}.pkl'
def ready(m): return [k for k in range(PARTS) if (m,k) not in busy and not os.path.exists(out(m,k)) and (m==G or os.path.exists(f'{O}/in/j{k}.pkl'))]
def finished(): return all(os.path.exists(out(m,k)) for m in [G]+J for k in range(PARTS))
def pick(cur):   # keep the loaded model while it has work; otherwise the model with most waiting work per GPU
    if cur and ready(cur): return cur
    c=[(len(ready(m))/(1+sum(v==m for v in on.values())),m) for m in [G]+J if ready(m)]; return max(c)[1] if c else None
def paths(l): return ('/home/ivany/lc_prompt_v2/hr','/tmp/ivany_lc_prompt_v2/hf',os.environ.get('LAB0_HOST',''),'cm0') if l==0 else ('/hdd/ivny/lc_prompt_v2/hr','/hdd/ivny/hf',os.environ.get(f'LAB{l}_HOST',''),{1:'cm1',3:'cm'}.get(l))
def ssh(l): return ['ssh','-o','BatchMode=yes','-o','ControlMaster=no','-o',f'ControlPath={K}/{paths(l)[3]}']
def sh(l,c,**k): return subprocess.run(['bash','-c',c] if l==2 else ssh(l)+[paths(l)[2],c],stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=120,**k)
def cp(l,a,b,back=False):
    h='' if l==2 else paths(l)[2]+':'; subprocess.run(['rsync','-a']+([] if l==2 else ['-e',' '.join(ssh(l))])+([h+a,b] if back else [a,h+b]),check=True,stdin=subprocess.DEVNULL,capture_output=True,timeout=600)
def free(l,g): z=sh(l,f'nvidia-smi -i {g} --query-gpu=memory.used --format=csv,noheader,nounits').stdout.strip(); return z.isdigit() and int(z)<300
def start(l,g,m):
    W,HF,_,_=paths(l); sh(l,f'mkdir -p {W}/tmp {W}/cache {W}/home'); cp(l,H+'/beta_worker.py',W+'/')
    c=f'cd {W}; P=$(readlink -f ~/miniconda3/envs/llm/bin/python); [ -x /hdd/ivny/lc_prompt_v2/env/bin/python ] && P=/hdd/ivny/lc_prompt_v2/env/bin/python; export HOME={W}/home HF_HUB_OFFLINE=1 TIKTOKEN_CACHE_DIR={os.path.dirname(W)}/cache XDG_CACHE_HOME={W}/cache VLLM_CACHE_ROOT={W}/cache/vllm TMPDIR={W}/tmp VLLM_NO_USAGE_STATS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={g}; unset HF_TOKEN; exec $P -u beta_worker.py {HF}/{m} 2>&1'
    p=subprocess.Popen(['bash','-c',c] if l==2 else ssh(l)+[paths(l)[2],c],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,errors='replace',start_new_session=True); return p
def wait(p,tag,f):
    for z in p.stdout:
        f.write(z); f.flush()
        if z.startswith(tag): return
    raise RuntimeError('worker ended')
def after(k):   # rewriting part k is back: clean as the pipeline does, make the judge prompts
    from lm_conf.confidence_metrics.distributionals import build_linguistic_judge_prompt as P
    t=pickle.load(open(out(G,k),'rb')); put(f'{O}/in/j{k}.pkl',dict(system='You are a careful assistant.',max_tokens=256,n=3,prompts=[P(c.strip().split('assistantfinal')[-1].strip()) for x in t for c in x]))
def slot(l,g):
    fails=0; f=open(f'{O}/log_{l}_{g}.txt','a'); W=paths(l)[0]
    while not finished() and fails<4:
        p=None; m=None
        try:
            with L: m=pick(None)
            if m is None or not free(l,g): time.sleep(30); continue
            with L: on[l,g]=m
            log('start',f'lab{l} gpu{g}',m); p=start(l,g,m); wait(p,'@@READY',f); log('ready',f'lab{l} gpu{g}',m)
            while True:
                with L:
                    q=pick(m)
                    if q!=m: k=None
                    else: k=ready(m)[0]; busy.add((m,k))
                if k is None:
                    if q is None and not finished() and m!=G: time.sleep(5); continue
                    break
                try:
                    a=f'{"g" if m==G else "j"}{k}.pkl'; b=f'{m}.{k}.out.pkl'; cp(l,f'{O}/in/{a}',W+'/'); t0=time.time(); p.stdin.write(f'{a} {b}\n'); p.stdin.flush(); wait(p,'@@DONE',f); cp(l,f'{W}/{b}',out(m,k)+f'.part{l}{g}',True)
                    r=pickle.load(open(out(m,k)+f'.part{l}{g}','rb')); n=pickle.load(open(f'{O}/in/{a}','rb')); assert len(r)==len(n['prompts']) and all(len(x)==n['n'] for x in r); os.replace(out(m,k)+f'.part{l}{g}',out(m,k)); sh(l,f'rm -f {W}/{b}'); 
                    if m==G: after(k)
                    fails=0; log('done',f'lab{l} gpu{g}',m,k,f'{time.time()-t0:.0f}s',{q:sum(os.path.exists(out(q,i)) for i in range(PARTS)) for q in [G]+J})
                finally:
                    with L: busy.discard((m,k))
        except Exception as e: fails+=1; log('FAIL',f'lab{l} gpu{g}',m,repr(e)[:200]); time.sleep(20)
        finally:
            with L: on.pop((l,g),None)
            if p:
                try: p.stdin.close()
                except Exception: pass
                try: p.wait(60)
                except Exception: os.killpg(p.pid,15)
                time.sleep(8)
def run():
    if not os.path.exists(f'{O}/in/g{PARTS-1}.pkl'):
        P=[p for r in rows() for p in r[4]]; print(len(P),'rewriting prompts x',RUNS); [put(f'{O}/in/g{k}.pkl',dict(system='You are a linguistic expert.',max_tokens=512,n=RUNS,prompts=P[k::PARTS])) for k in range(PARTS)]
    [after(k) for k in range(PARTS) if os.path.exists(out(G,k)) and not os.path.exists(f'{O}/in/j{k}.pkl')]
    T=[threading.Thread(target=slot,args=x) for x in SLOT]; [t.start() for t in T]; [t.join() for t in T]; log('ALL FINISHED' if finished() else 'INCOMPLETE'); sys.exit(not finished())
def one(t): d,m,s,a,y=t; return [dict(dataset=d,model=m,method='beta_guided_'+s,run=i+1,**metrics(a[:,i].astype(float),y)) for i in range(RUNS)]
def report():
    from multiprocessing import Pool; num=lambda t:(lambda z:min(float(z.group(1)),100)/100 if z else np.nan)(re.search(r'(\d+(?:\.\d+)?)',t)); q=[(d,m,s,x) for d,m,s,x,_ in rows()]; N=sum(len(x) for *_,x in q); A=np.full((N,RUNS,9),np.nan,'float32'); T=np.empty((N,RUNS),object)
    for k in range(PARTS):
        T[k::PARTS]=np.array([[c.strip().split('assistantfinal')[-1].strip() for c in x] for x in pickle.load(open(out(G,k),'rb'))],object)
        for j,m in enumerate(J): A[k::PARTS,:,3*j:3*j+3]=np.array([[num(c) for c in x] for x in pickle.load(open(out(m,k),'rb'))]).reshape(-1,RUNS,3)
    print('unread',np.isnan(A).mean(),'empty rewrites',np.mean([[not c for c in x] for x in T]),'long rewrites',np.mean([[len(c)>1500 for c in x] for x in T])); V=[]; n=0
    for d,m,s,x in q: V.append((d,m,s,A[n:n+len(x)],(x.accuracy.astype(float).to_numpy()==1).astype(float))); n+=len(x)
    put(f'{O}/rewrites_scores.pkl',dict(cells=[(d,m,s,len(x)) for d,m,s,x in q],rewrites=T,scores=A))
    with Pool(12) as p: M=pd.DataFrame(sum(p.map(one,V,chunksize=1),[]))
    M.to_csv(R+'/followup/beta_runs.csv',index=False); print(M.groupby(['dataset','method','run'])[['gece','fd','ece','auroc','dauroc']].mean().groupby(['dataset','method']).agg(['mean','std']).round(4).to_string())
if __name__=='__main__': dict(run=run,report=report)[sys.argv[1]]()
