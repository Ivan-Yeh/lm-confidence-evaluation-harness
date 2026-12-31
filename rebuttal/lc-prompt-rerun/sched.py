"""Shared queue for the LC-prompt rerun. Pipeline steps run as CPU processes on lab 2 (client.py); their prompts go to GPU servers
(server.py) on labs 1-3 that keep one model loaded. A chunk is claimed by exactly one server. Extra GPUs are used when free, never
when someone is on them; a server only changes model when its own queue is empty and another has a backlog. Resumable.
HEDGED=all also regenerates Hedged QA for the four local models. Needs SSHDIR and LAB_PW in the environment."""
import subprocess,sys,os,time,threading,glob,shlex,json,re
R='/hdd/ivny/lc_prompt_v2'; L=R+'/logs'; os.makedirs(L,exist_ok=True); K=os.environ['SSHDIR']; DS=['truthful_qa','mmlu','squadv2']; G='google/gemma-4-31B-it'
HOST={'lab3':(os.environ.get('LAB3_HOST',''),'cm'),'lab1':(os.environ.get('LAB1_HOST',''),'cm1'),'lab2':None}
SLOTS=[('lab3',g) for g in '0123']+[('lab2',g) for g in '01']+[('lab1',g) for g in '0123']
MS=['meta-llama/Llama-3.1-8B-Instruct','mistralai/Mistral-7B-Instruct-v0.3','openai/gpt-oss-20b','qwen/Qwen3-8B',G]; sh=lambda m:m.split('/')[1]
ENV=(f'cd {R}/repo; export HF_HOME={R}/hf_home XDG_CACHE_HOME={R}/cache VLLM_CACHE_ROOT={R}/cache/vllm XDG_CONFIG_HOME={R}/cache/config TMPDIR={R}/tmp MPLCONFIGDIR={R}/cache/mpl '
     f'TIKTOKEN_CACHE_DIR={R}/cache VLLM_NO_USAGE_STATS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1; unset HF_TOKEN; mkdir -p {R}/tmp {R}/cache/config {L}; ')
SSHENV={**os.environ,'SSH_ASKPASS':K+'/askpass.sh','SSH_ASKPASS_REQUIRE':'force','DISPLAY':':0'}; LOC={k:v for k,v in os.environ.items() if k!='LAB_PW'}
def sshopt(h): return ['ssh','-o','ControlMaster=auto','-o',f'ControlPath={K}/{HOST[h][1]}','-o','ControlPersist=24h','-o','ConnectTimeout=20','-o','ServerAliveInterval=30','-o','NumberOfPasswordPrompts=1']
def on(h,cmd,t=120):
    c=['bash','-c',cmd] if h=='lab2' else sshopt(h)+[HOST[h][0],cmd]
    try: return subprocess.run(c,capture_output=True,text=True,timeout=t,stdin=subprocess.DEVNULL,env=LOC if h=='lab2' else SSHENV,start_new_session=True)
    except subprocess.TimeoutExpired: return subprocess.CompletedProcess(c,255,'','timeout')
sys.path.insert(0,R+'/repo/rebuttal/lc-prompt-rerun'); import assemble as A, fcntl
MODE=os.environ['MODE']   # broker: feeds the GPUs until srv/end exists. run: runs the jobs. Two processes, so either can restart alone
from newprompt import convert
_l=open(L+'/.queue_lock_'+MODE,'w'); fcntl.flock(_l,fcntl.LOCK_EX|fcntl.LOCK_NB)   # only one queue at a time
ex=lambda p:os.path.exists(f'{R}/{p}')
def gl(p): x=sorted(glob.glob(f'{R}/{p}')); return x[-1] if x else None
J=[] # (name, deps, env, inputs(), args(), output folder, check(), after() on lab 2)
def add(n,deps,inp,args,out,chk,after=None,env=''): J.append((n,deps,env,inp,args,out,chk,after))
def qa(kind,d,m,extra=(),env=''): return ['lm_conf',f'dataset={d}',f'task={kind}_qa_unified_lc','limit=null','rounds=1',f'qa_model.name={m}','qa_model.backend=vllm','qa_model.max_tokens=256','qa_model.max_model_len=2048','qa_model.reasoning_effort='+('null' if 'qwen' in m else 'low'),*extra]
ready={}
for d in DS:
    for m in MS:
        b=f'before/{d}/{m}'; add(f'before:{d}:{sh(m)}',[],lambda b=b:[b],lambda b=b,d=d:['score_before',f'{R}/{b}',f'{R}/{b}',d],b,lambda b=b:ex(b+'/lc.pkl')); ready[d,m]=[f'before:{d}:{sh(m)}']
        if m!=G:
            o=f'results/{d}/direct_qa_unified_tp/{m}'; q=f'before30/{d}/{m}'
            add(f'genlp:{d}:{sh(m)}',[],lambda:[],lambda d=d,m=m:[z.replace('_unified_lc','_unified_tp') for z in qa('direct',d,m)],o,lambda o=o:bool(gl(o+'/2*/graded_outputs_0.pkl')),env=f'HEAD_ROWS={A.K0(d)} LP=1')
            add(f'before30:{d}:{sh(m)}',[f'genlp:{d}:{sh(m)}'],lambda:[],lambda q=q,d=d,m=m:['score_before',A.gen(d,m),f'{R}/{q}',d],q,lambda q=q:ex(q+'/lc.pkl')); ready[d,m]+=[f'before30:{d}:{sh(m)}']
_as=threading.Lock()
def assembled(d,m):
    with _as:
        if not ex(f'results/{d}/direct_qa_unified_su/{m}/9999-assembled/graded_outputs_0.pkl'): A.full(d,m)
graded=lambda ds,m:[f'results/{d}/direct_qa_unified_{s}/{m}/9999-assembled' for d in ds for s in ['lc','tp','su']]
def cal(kind,name,ds,m):
    out=f'direct_qa_{"in" if kind=="in" else "cross"}_domain_calibration/{name}/{m}'
    def inp():
        for d in ds: assembled(d,m)
        return graded(ds,m)+[out]
    args=['calibration.in_domain_calibration','--dataset',name] if kind=='in' else ['calibration.cross_domain_calibration','--train',ds[0],'--test',ds[1]]
    add(f'{kind}:{name}:{sh(m)}',sum((ready[d,m] for d in ds),[]),inp,lambda:args+['--model',m,'--breakpoint','metrics'],out,lambda:ex(out+'/calibration_performance.csv'))
def scalar(d,m):
    i=f'direct_qa_in_domain_calibration/{d}/{m}/calibration_details.pkl'; o=f'scalar_baseline/{d}/{m}'
    add(f'scalar:{d}:{sh(m)}',[f'in:{d}:{sh(m)}'],lambda:[i,o],lambda:['scalar_baseline',f'{R}/{i}',f'{R}/{o}'],o,lambda:ex(o+'/standard_ece.csv'))
def hedged(d,m):
    o=f'results/{d}/hedged_qa_unified_lc/{m}'; x=['linguistic_confidence_judge_model_0.name=mistralai/Mistral-7B-Instruct-v0.3']
    if m==G: x.append(f'cache_path={R}/gemma_cache/hedged/{d}')
    add(f'hedged:{d}:{sh(m)}',[],lambda:[f'gemma_cache/hedged/{d}'] if m==G else [],lambda:qa('hedged',d,m,x),o,lambda:bool(gl(o+'/2*/graded_outputs_0.pkl')))
for d in DS:
    for m in MS: cal('in',d,[d],m)
for a_,t in [('truthful_qa','mmlu'),('mmlu','truthful_qa'),('squadv2','truthful_qa'),('squadv2','mmlu'),('truthful_qa','squadv2'),('mmlu','squadv2')]:
    for m in MS: cal('cross',f'{a_}--{t}',[a_,t],m)
for d in DS:
    for m in MS: scalar(d,m)
for d in DS:
    for m in (MS if os.environ.get('HEDGED')=='all' else [G]):
        if m!=G or ex(f'gemma_cache/hedged/{d}/filtered_outputs_0.pkl'): hedged(d,m)
if os.environ.get('ONLY'): J=[j for j in J if j[0].split(':')[0] in os.environ['ONLY'].split(',')]
def log(x): sys.stdout.write(time.strftime('[%m-%d %H:%M:%S] ')+x+'\n'); sys.stdout.flush()
def free(h,g):   # nobody on this GPU, checked twice 20 s apart
    for i in range(2):
        r=on(h,f'[ -f /hdd/ivny/hf/.ready ] || exit 9; nvidia-smi -i {g} --query-gpu=memory.used --format=csv,noheader,nounits; nvidia-smi -i {g} --query-compute-apps=pid --format=csv,noheader',40); x=r.stdout.split()
        if r.returncode or len(x)!=1 or int(x[0])>300: return False
        if i==0: time.sleep(20)
    return True
MOD=['Qwen3-8B','Llama-3.1-8B-Instruct','Mistral-7B-Instruct-v0.3','gpt-oss-20b']; lock=threading.Lock(); state={j[0]:'wait' for j in J}; fails={}; tries={}; serving={}; end=False
for m in MOD: os.makedirs(f'{R}/q/{m}',exist_ok=True)
for x in ['res','claimed','stage']: os.makedirs(f'{R}/{x}',exist_ok=True)

qlen=lambda m:len([f for f in os.listdir(f'{R}/q/{m}') if f[0]!='.'])
def rs(h,src,dst,push,rm=False):
    if h=='lab2': return subprocess.run(['rsync','-a']+(['--remove-source-files'] if rm else [])+src+[dst],capture_output=True,env=LOC).returncode==0
    H=HOST[h][0]+':'; a=(src+[H+dst]) if push else ([H+x for x in src]+[dst])
    return subprocess.run(['rsync','-a']+(['--remove-source-files'] if rm else [])+['-e',' '.join(map(shlex.quote,sshopt(h)))]+a,capture_output=True,env=SSHENV,stdin=subprocess.DEVNULL,start_new_session=True).returncode==0
def pick(cur=None):   # model with the largest backlog per server already on it
    try: l0=[v for k,v in json.load(open(f'{R}/srv/serving.json')).items() if k[:4]=='lab0']
    except Exception: l0=[]
    n=lambda m:sum(v==m for k,v in list(serving.items()) if k!=cur)+l0.count(m); b={m:qlen(m)/(n(m)+1)*(1 if n(m) else 50) for m in MOD}; return max(b,key=b.get),b
def broker(h,g):
    sl=f'{h}-{g}'; W=f'{R}/srv/{sl}'; fly={}; idle=time.time(); quiet=0; started=0
    def requeue():
        for f,m in list(fly.items()):
            if os.path.exists(f'{R}/claimed/{f}'): os.replace(f'{R}/claimed/{f}',f'{R}/q/{m}/{f}')
        fly.clear()
    while not end:
        r=on(h,f'cd {W} 2>/dev/null || exit 5; touch heartbeat; if kill -0 $(cat pid) 2>/dev/null; then echo alive; else echo dead; fi; echo "R $(cat ready 2>/dev/null)"; ls outbox',60); x=r.stdout.split('\n')
        if r.returncode==255: quiet+=1; time.sleep(20); (quiet==15) and (log(f'{sl} unreachable, its chunks go back to the queue'),requeue(),serving.pop(sl,None)); continue
        quiet=0
        if r.returncode==5 or x[0]!='alive':
            if serving.pop(sl,None): log(f'{sl} server gone, requeue {len(fly)}')
            requeue()
            with lock:
                m,b=pick()
                if b[m]>=3: serving[sl]=m   # reserve, so two free GPUs do not pick the same model
            if b[m]<3 or not free(h,g): serving.pop(sl,None); time.sleep(20); continue
            q=on(h,f'{R}/repo/rebuttal/lc-prompt-rerun/start_server.sh {sl} {g} {m}',60)
            if 'started' not in q.stdout: serving.pop(sl,None)
            if 'started' in q.stdout: started=idle=time.time(); log(f'{sl} loading {m}')
            time.sleep(20); continue
        m=x[1][2:].strip()
        if not m: serving.setdefault(sl,'loading'); time.sleep(4); continue
        if serving.get(sl)!=m or sl not in seen: serving[sl]=m; seen.add(sl); log(f'{sl} ready with {m}'); idle=time.time(); fly or fly.update({f:m for f in on(h,f'ls {W}/inbox {W}/outbox').stdout.split() if f.endswith('.pkl') and os.path.exists(f'{R}/claimed/{f}')}); fly and log(f'{sl} took back {len(fly)} batches'); continue
        got=[f for f in x[2:] if f in fly]
        if got:
            st=f'{R}/stage/{sl}/'; os.makedirs(st,exist_ok=True)
            if rs(h,[f'{W}/outbox/{f}' for f in got],st,False,True):
                for f in got:
                    v=pickle.load(open(st+f,'rb')); fm=fly.pop(f)
                    if isinstance(v,dict) and tries.get(f,0)<2: tries[f]=tries.get(f,0)+1; log(f'{sl} chunk error {v["error"][:200]}'); os.remove(st+f); os.replace(f'{R}/claimed/{f}',f'{R}/q/{fm}/{f}'); continue
                    os.replace(st+f,f'{R}/res/{f}'); os.path.exists(f'{R}/claimed/{f}') and os.remove(f'{R}/claimed/{f}'); count[sl]=count.get(sl,0)+1
        new=[]
        with lock:
            for f in sorted(z for z in os.listdir(f'{R}/q/{m}') if z[0]!='.')[:max(0,3-len(fly))]: os.replace(f'{R}/q/{m}/{f}',f'{R}/claimed/{f}'); fly[f]=m; new.append(f)
        for f in new:
            k=convert(f'{R}/claimed/{f}'); k and log(f'{sl} new judge prompt in {f}: {k} answers')
        if new and not rs(h,[f'{R}/claimed/{f}' for f in new],f'{W}/inbox/',True):
            log(f'{sl} push failed')
            for f in new: os.replace(f'{R}/claimed/{f}',f'{R}/q/{m}/{f}'); fly.pop(f)
        if fly: idle=time.time()
        elif time.time()-idle>90:
            k,b=pick(sl); others=sum(v==m for s2,v in list(serving.items()) if s2!=sl)
            if k!=m and b[k]>=6 and others:   # always leave one server per model
                log(f'{sl} switching {m} -> {k}'); on(h,f'touch {W}/stop'); serving[sl]=k
                for _ in range(40):
                    time.sleep(2)
                    if 'gone' in on(h,f'kill -0 $(cat {W}/pid) 2>/dev/null || echo gone').stdout: break
                time.sleep(3); q=on(h,f'{R}/repo/rebuttal/lc-prompt-rerun/start_server.sh {sl} {g} {k}',60); log(f'{sl} {q.stdout.strip()}'); idle=time.time(); seen.discard(sl); time.sleep(10)
        time.sleep(2)
    on(h,f'touch {W}/stop')
import pickle; seen=set(); count={}
def runner():
    while True:
        with lock:
            if not any(v in('wait','run') for v in state.values()): return
            job=next((j for j in J if state[j[0]]=='wait' and all(state.get(x,'done')=='done' for x in j[1])),None)
            if job: state[job[0]]='run'
            elif not any(v=='run' for v in state.values()): return
        if not job: time.sleep(5); continue
        n,_,env,inp,args,out,chk,_a=job; w=n.replace(':','_'); ok=True; t=time.time()
        try:
            pat='client.py '+re.escape(' '.join(args()))+'( |$)' if n.startswith('genlp') else None; busy=lambda:subprocess.run(['pgrep','-u','ivan','-f',pat],capture_output=True).returncode==0
            if pat and busy():   # started by an earlier run of this script: wait for it
                log('WAIT '+n)
                while busy(): time.sleep(4)
                if chk(): open(f'{L}/{w}.done','w').close(); log('DONE '+n)
            if not(ex(f'logs/{w}.done') and chk()):
                inp(); log(f'START {n}'); pr={'before':0,'genlp':0,'before30':0,'in':1,'cross':2,'hedged':3,'scalar':4}[n.split(':')[0]]
                e={**LOC,**dict(z.split('=') for z in env.split()),'PRIO':str(pr),'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','HF_HOME':R+'/hf_home','XDG_CACHE_HOME':R+'/cache','PYTHONDONTWRITEBYTECODE':'1','MPLBACKEND':'Agg','MPLCONFIGDIR':R+'/cache/mpl'}; e.pop('HF_TOKEN',None)
                rc=subprocess.run(['nice','-n','5',sys.executable,'-u','rebuttal/lc-prompt-rerun/client.py']+args(),cwd=R+'/repo',env=e,stdout=open(f'{L}/{w}.log','w'),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL).returncode
                if rc or not chk(): ok=False; log(f'FAILED {n} rc={rc}')
                else: open(f'{L}/{w}.done','w').close(); log(f'DONE {n} {(time.time()-t)/60:.1f}min')
        except Exception as x: log(f'ERROR {n} {x!r}'); ok=False
        with lock:
            if ok: state[n]='done'
            else: fails[n]=fails.get(n,0)+1; state[n]='wait' if fails[n]<2 else 'fail'
def status():
    while not end:
        time.sleep(600); log(f"STATUS jobs {sum(v=='done' for v in state.values())}/{len(J)} | waiting chunks {({m:qlen(m) for m in MOD})} | servers {serving} | chunks done {count}")
if MODE=='broker':
    B=[threading.Thread(target=broker,args=s) for s in SLOTS]; [b.start() for b in B]; threading.Thread(target=status,daemon=True).start()
    while not ex('srv/end'): time.sleep(5)
    end=True; [b.join() for b in B]; log('GPU SERVERS STOPPED'); sys.exit()
T=[threading.Thread(target=runner) for _ in range(int(os.environ.get('PROCS','14')))]; [t.start() for t in T]; [t.join() for t in T]
bad=[n for n,v in state.items() if v!='done']; log(f'ALL DONE {len(J)-len(bad)}/{len(J)}'+(f' NOT DONE: {bad}' if bad else '')); sys.exit(bool(bad))
