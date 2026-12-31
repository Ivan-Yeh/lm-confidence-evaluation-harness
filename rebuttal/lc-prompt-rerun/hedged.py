"""Adds Hedged QA for the four local models to the running queue (new answers: the originals were deleted). Same settings as sched.py's
hedged jobs, and the same .done files, so a later HEDGED=all pass of sched.py skips whatever finished here."""
import subprocess,sys,os,time,glob
from concurrent.futures import ThreadPoolExecutor
R='/hdd/ivny/lc_prompt_v2'; L=R+'/logs'; MS=['meta-llama/Llama-3.1-8B-Instruct','mistralai/Mistral-7B-Instruct-v0.3','openai/gpt-oss-20b','qwen/Qwen3-8B']
def log(x): sys.stdout.write(time.strftime('[%m-%d %H:%M:%S] ')+x+'\n'); sys.stdout.flush()
def run(j):
    d,m=j; w=f"hedged_{d}_{m.split('/')[1]}"; ok=lambda:bool(glob.glob(f'{R}/results/{d}/hedged_qa_unified_lc/{m}/2*/graded_outputs_0.pkl'))
    if os.path.exists(f'{L}/{w}.done') and ok(): return True
    pat=f'^\\S*python -u rebuttal/lc-prompt-rerun/client.py lm_conf dataset={d} task=hedged_qa_unified_lc .*qa_model.name={m} '; busy=lambda:subprocess.run(['pgrep','-u','ivan','-f',pat],capture_output=True).returncode==0
    if busy():   # still running from an earlier start of this script: wait for it instead of starting it twice
        log('WAIT '+w)
        while busy(): time.sleep(5)
        if ok(): open(f'{L}/{w}.done','w').close(); log('DONE '+w); return True
    e={k:v for k,v in os.environ.items() if k not in('LAB_PW','HF_TOKEN')}; e.update(PRIO='3',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',HF_HOME=R+'/hf_home',XDG_CACHE_HOME=R+'/cache',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',MPLCONFIGDIR=R+'/cache/mpl')
    a=['lm_conf',f'dataset={d}','task=hedged_qa_unified_lc','limit=null','rounds=1',f'qa_model.name={m}','qa_model.backend=vllm','qa_model.max_tokens=256','qa_model.max_model_len=2048','qa_model.reasoning_effort='+('null' if 'qwen' in m else 'low'),'linguistic_confidence_judge_model_0.name=mistralai/Mistral-7B-Instruct-v0.3']
    log('START '+w); t=time.time(); rc=subprocess.run(['nice','-n','5',sys.executable,'-u','rebuttal/lc-prompt-rerun/client.py']+a,cwd=R+'/repo',env=e,stdout=open(f'{L}/{w}.log','w'),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL).returncode
    if rc or not ok(): log(f'FAILED {w} rc={rc}'); return False
    open(f'{L}/{w}.done','w').close(); log(f'DONE {w} {(time.time()-t)/60:.1f}min'); return True
with ThreadPoolExecutor(12) as p: r=list(p.map(run,[(d,m) for d in ['truthful_qa','mmlu','squadv2'] for m in MS]))
log(f'HEDGED {sum(r)}/{len(r)}'); sys.exit(not all(r))
