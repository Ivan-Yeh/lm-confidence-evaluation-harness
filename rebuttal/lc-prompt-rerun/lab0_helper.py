"""Adds lab 0's GPUs to the queue that sched.py is already running (lab 0 has another user name and no /hdd, so its server files live in
~/lc_prompt_v2). ALL RESULTS ARE SAVED ON LAB 2: finished chunks are moved back to /hdd/ivny/lc_prompt_v2/res and removed from lab 0.
Claims whole chunks from behind the front 12 of the shared queue, and only when at least 4 wait, so it stays clear of sched.py, which takes from the front.
Same server.py / start_server.sh, with the paths rewritten. Needs SSHDIR. Stops when sched.py ends."""
import subprocess,os,time,threading,pickle,shlex,json
from newprompt import convert
R='/hdd/ivny/lc_prompt_v2'; Z='/home/ivany/lc_prompt_v2'; H=os.environ['LAB0_HOST']; K=os.environ['SSHDIR']; S=['ssh','-o','BatchMode=yes','-o',f'ControlPath={K}/cm0','-o','ConnectTimeout=20']
MOD=['Llama-3.1-8B-Instruct','Mistral-7B-Instruct-v0.3','gpt-oss-20b','Qwen3-8B']; lock=threading.Lock(); serving={}; count={}; tries={}
def log(x): print(time.strftime('[%m-%d %H:%M:%S] ')+x,flush=True)
def on(c,t=90):
    try: return subprocess.run(S+[H,c],capture_output=True,text=True,timeout=t,stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired: return subprocess.CompletedProcess(c,255,'','timeout')
def rs(a): return subprocess.run(['rsync','-a','-e',' '.join(map(shlex.quote,S))]+a,capture_output=True,stdin=subprocess.DEVNULL).returncode==0
def waiting(m): return sorted(f for f in os.listdir(f'{R}/q/{m}') if f[0]!='.')
def others():   # servers on labs 1-3, written by idle_release.py
    try: return {s:m for s,m in json.load(open(f'{R}/srv/serving.json')).items() if s[:4]!='lab0'}
    except Exception: return {}
def alive(): return subprocess.run(['pgrep','-u','ivan','-f',r'^\S*python -u rebuttal/lc-prompt-rerun/sched.py'],env={**os.environ},capture_output=True).returncode==0
def load(sl,g,m):
    r=on(f'{Z}/repo/rebuttal/lc-prompt-rerun/start_server.sh {sl} {g} {m}'); ok='started' in r.stdout; log(f'{sl} {r.stdout.strip() or r.stderr.strip()[-150:]} ({m})')
    if ok: serving[sl]=m
    return ok
def broker(g):
    sl=f'lab0-{g}'; W=f'{Z}/srv/{sl}'; fly={}; idle=time.time(); quiet=0; first=True
    def requeue():
        for f,m in fly.items():
            if os.path.exists(f'{R}/claimed/{f}'): os.replace(f'{R}/claimed/{f}',f'{R}/q/{m}/{f}')
        fly.clear()
    while alive():
        r=on(f'cd {W} 2>/dev/null || exit 5; touch heartbeat; if kill -0 $(cat pid) 2>/dev/null; then echo alive; else echo dead; fi; echo "R $(cat ready 2>/dev/null)"; ls outbox'); x=r.stdout.split('\n')
        if r.returncode==255:
            quiet+=1
            if quiet==15: log(f'{sl} unreachable, its chunks go back'); requeue()
            time.sleep(20); continue
        quiet=0
        if r.returncode==5 or x[0]!='alive':
            if serving.pop(sl,None): log(f'{sl} server gone, giving back {len(fly)}')
            requeue()
            with lock:   # load a model only when it has work waiting; otherwise leave the GPU free
                n=lambda k:sum(v.startswith(k) for s,v in {**others(),**serving}.items() if s!=sl); M=[k for k in MOD if f'.ready_{k}' in on(f'ls -A {Z}/hf/').stdout.split()] or MOD[:1]; k=max(M,key=lambda k:len(waiting(k))/(n(k)+1)); ok=len(waiting(k))>=4 and load(sl,g,k)
            time.sleep(20 if ok else 15); continue
        m=x[1][2:].strip()
        if not m: time.sleep(4); continue
        if serving.get(sl)!=m+' ready': serving[sl]=m+' ready'; idle=time.time(); log(f'{sl} ready with {m}')
        if first:   # after a restart of this script: take back the chunks this server is already working on
            first=False; fly.update({f:m for f in on(f'ls {W}/inbox {W}/outbox').stdout.split() if f.endswith('.pkl') and os.path.exists(f'{R}/claimed/{f}')}); fly and log(f'{sl} took back {len(fly)} chunks')
        got=[f for f in x[2:] if f in fly]; st=f'{R}/stage/{sl}/'; os.makedirs(st,exist_ok=True)
        if got and rs(['--remove-source-files']+[f'{H}:{W}/outbox/{f}' for f in got]+[st]):
            for f in got:
                v=pickle.load(open(st+f,'rb')); fm=fly.pop(f)
                if isinstance(v,dict) and tries.get(f,0)<2: tries[f]=tries.get(f,0)+1; log(f'{sl} chunk error {v["error"][:200]}'); os.remove(st+f); os.replace(f'{R}/claimed/{f}',f'{R}/q/{fm}/{f}'); continue
                os.replace(st+f,f'{R}/res/{f}'); os.path.exists(f'{R}/claimed/{f}') and os.remove(f'{R}/claimed/{f}'); count[sl]=count.get(sl,0)+1
        new=[]
        with lock:
            for _ in range(3-len(fly)):
                w=waiting(m)
                if len(w)<4: break
                try: c=w[min(12,len(w)-1)]; os.replace(f'{R}/q/{m}/{c}',f'{R}/claimed/{c}')   # most urgent chunk that sched.py's servers cannot be reaching for
                except FileNotFoundError: continue
                fly[c]=m; new.append(c)
        for f in new:
            k=convert(f'{R}/claimed/{f}'); k and log(f'{sl} new judge prompt in {f}: {k} answers')
        if new and not rs([f'{R}/claimed/{f}' for f in new]+[f'{H}:{W}/inbox/']):
            log(f'{sl} push failed')
            for f in new: os.replace(f'{R}/claimed/{f}',f'{R}/q/{m}/{f}'); fly.pop(f)
        if fly: idle=time.time()
        elif time.time()-idle>60:
            n=lambda k:sum(v.startswith(k) for s,v in {**others(),**serving}.items() if s!=sl); k=max(MOD,key=lambda k:len(waiting(k))/(n(k)+1))
            if (k!=m and len(waiting(k))>=4) or time.time()-idle>180:
                log(f'{sl} idle, releasing {m}'); serving.pop(sl,None); on(f'touch {W}/stop'); time.sleep(20); idle=time.time()
        time.sleep(2)
    requeue(); on(f'touch {W}/stop'); log(f'{sl} stopped')
# GPU 0 (48 GB) is off limits, at the user's request
T=[threading.Thread(target=broker,args=(g,)) for g in '123']; [t.start() for t in T]; t0=time.time()
while any(t.is_alive() for t in T):
    time.sleep(5)
    if time.time()-t0>600: t0=time.time(); log(f'STATUS {serving} chunks done {count}')
