"""The repo's DeBERTa entailment model (same class, 8-bit) kept loaded on a GPU. inbox/<id>.pkl = list of (premise, hypothesis) -> outbox/<id>.pkl = class ids."""
import sys,os,glob,pickle,time; sys.path.insert(0,os.getcwd())
from lm_conf.confidence_metrics.semantics import EntailmentDeberta
W='/hdd/ivny/lc_prompt_v2/srv/nli'; [os.makedirs(f'{W}/{x}',exist_ok=True) for x in['inbox','outbox']]; m=EntailmentDeberta(); import torch
def run(x):
    out=[]; i=0; b=32
    while i<len(x):
        try: out+=m.check_implication_batch([a for a,_ in x[i:i+b]],[c for _,c in x[i:i+b]],batch_size=b); i+=b
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache(); assert b>1; b//=2; print('batch size ->',b,flush=True)
    return out
print('READY',flush=True); last=time.time()
while time.time()-last<5400 and not os.path.exists(W+'/stop'):
    q=glob.glob(W+'/inbox/*.pkl')
    if not q: time.sleep(.3); continue
    n=os.path.basename(q[0]); p=pickle.load(open(q[0],'rb')); t=time.time(); ix=sorted(range(len(p)),key=lambda i:len(p[i][0])+len(p[i][1])); r=run([p[i] for i in ix]); o=[None]*len(p)
    for i,v in zip(ix,r): o[i]=v
    pickle.dump(o,open(f'{W}/{n}.tmp','wb')); os.replace(f'{W}/{n}.tmp',f'{W}/outbox/{n}'); os.remove(q[0]); last=time.time(); print(n,len(p),f'{time.time()-t:.0f}s',flush=True)
