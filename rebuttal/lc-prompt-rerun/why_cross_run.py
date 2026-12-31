"""Runs why_cross.py for every cell, 12 at a time. Resumable: finished cells are skipped."""
import os,sys,time,subprocess; from concurrent.futures import ThreadPoolExecutor
R='/hdd/ivny/lc_prompt_v2'; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from followup import DS,MS
def log(x): print(time.strftime('[%m-%d %H:%M:%S] ')+x,flush=True)
def run(j):
    k,d,m=j; w=f"why_{k}_{d}_{m.split('/')[1]}"; f=f'{R}/why_cross/{k}/{d}/{m}.pkl'
    for a in range(2):
        if os.path.exists(f): return True
        log('START '+w); e={**os.environ,'PRIO':'6','CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','HF_HOME':R+'/hf_home','XDG_CACHE_HOME':R+'/cache','PYTHONDONTWRITEBYTECODE':'1'}
        rc=subprocess.run(['nice','-n','5',sys.executable,'-u','rebuttal/lc-prompt-rerun/client.py','why_cross',k,d,m],cwd=R+'/repo',env=e,stdout=open(f'{R}/logs/{w}.log','w'),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL).returncode
        log(('DONE ' if os.path.exists(f) else f'FAILED rc={rc} ')+w)
    return os.path.exists(f)
with ThreadPoolExecutor(12) as p: r=list(p.map(run,[('again','-',m) for m in MS]+[('shift',d,m) for d in DS for m in MS]+[('correct',d,m) for d in DS for m in MS]))
log(f'WHY-CROSS {sum(r)}/{len(r)}'); sys.exit(not all(r))
