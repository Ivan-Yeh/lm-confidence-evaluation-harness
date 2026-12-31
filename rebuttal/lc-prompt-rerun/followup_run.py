"""Runs followup.py for all 15 in-domain cells once at most 8 main jobs are left, behind them in the queue. Resumable: finished cells are skipped."""
import os,sys,glob,time,subprocess; from concurrent.futures import ThreadPoolExecutor
R='/hdd/ivny/lc_prompt_v2'; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from followup import DS,MS,O
def log(x): print(time.strftime('[%m-%d %H:%M:%S] ')+x,flush=True)
left=lambda:75-sum(len(glob.glob(f'{R}/logs/{k}_*.done')) for k in['in','cross','scalar','hedged'])
def run(j):
    k,d,m=j; s=m.split('/')[1]; w=f'followup_{k}_{d}_{s}'; f=f'{O}/{k}/{d}/{m}.pkl'
    while not os.path.exists(f'{R}/logs/scalar_{d}_{s}.done'): time.sleep(10)
    for a in range(2):
        if os.path.exists(f): return True
        log('START '+w); e={**os.environ,'PRIO':'6','CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','HF_HOME':R+'/hf_home','XDG_CACHE_HOME':R+'/cache','PYTHONDONTWRITEBYTECODE':'1'}
        rc=subprocess.run(['nice','-n','5',sys.executable,'-u','rebuttal/lc-prompt-rerun/client.py','followup',k,d,m],cwd=R+'/repo',env=e,stdout=open(f'{R}/logs/{w}.log','w'),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL).returncode
        log(('DONE ' if os.path.exists(f) else f'FAILED rc={rc} ')+w)
    return os.path.exists(f)
while left()>8: time.sleep(20)
log('main runs nearly done, starting follow-ups')
with ThreadPoolExecutor(10) as p: r=list(p.map(run,[(k,d,m) for d in DS for k in['regrade','rescore'] for m in MS]))
subprocess.run([sys.executable,'rebuttal/lc-prompt-rerun/followup.py','report'],cwd=R+'/repo'); log(f'FOLLOW-UPS {sum(r)}/{len(r)}'); sys.exit(not all(r))
