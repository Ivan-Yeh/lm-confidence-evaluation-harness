"""Keeps ONE model loaded on one GPU and answers task files until told to stop. Args: <slot name> <model folder>
inbox/<task>.pkl = dict(system,prompts,template,sampling) -> outbox/<task>.pkl = list of n texts per prompt.
Leaves the GPU if the controller has not touched `heartbeat` for 30 min."""
import sys,os,pickle,time,glob,traceback
def main():
    slot,model=sys.argv[1:3]; W=f'/hdd/ivny/lc_prompt_v2/srv/{slot}'; [os.makedirs(f'{W}/{x}',exist_ok=True) for x in['inbox','outbox']]
    hb=W+'/heartbeat'; open(hb,'w').close()
    from vllm import LLM,SamplingParams
    llm=LLM(model='/hdd/ivny/hf/'+model,max_model_len=10240 if 'gpt' in model else 6144,gpu_memory_utilization=float(os.environ.get("UTIL",".92")),trust_remote_code=True)
    tk=llm.get_tokenizer(); special=set(tk.all_special_tokens)
    def lp(c):   # (text, mean token log-probability), same token selection as lm_conf/models/vllm_model.py and vllm_qwen3.py
        t=c.text; t=(t.rsplit('assistantfinal',1)[-1] if 'Qwen' not in model else t).strip(); k=len(tk.encode(t,add_special_tokens=False)); v=[]
        for d in c.logprobs or []:
            if d:
                z=next(iter(d.values())); w=z.decoded_token
                if w not in special and ('Qwen' in model or not(w.startswith('<|') and w.endswith('|>'))): v.append(z.logprob)
        v=v[-k:] if k>0 else v
        return (t,sum(v)/len(v) if v else None)
    open(W+'/ready','w').write(model); print('READY',model,flush=True); done=0
    while not os.path.exists(W+'/stop') and time.time()-os.path.getmtime(hb)<1800:
        q=sorted(glob.glob(W+'/inbox/*.pkl'))
        if not q: time.sleep(.5); continue
        n=os.path.basename(q[0]); t0=time.time()
        try:
            if not os.path.exists(q[0]): continue
            t=pickle.load(open(q[0],'rb')); o=llm.chat([[{'role':'system','content':t['system']},{'role':'user','content':p}] for p in t['prompts']],SamplingParams(**t['sampling'],**({'logprobs':1} if t.get('lp') else {})),chat_template_kwargs=t['template'],use_tqdm=False)
            r=[[lp(c) if t.get('lp') else c.text for c in x.outputs] for x in o]; assert len(r)==len(t['prompts'])
        except Exception as e: traceback.print_exc(); r={'error':repr(e)}
        pickle.dump(r,open(f'{W}/{n}.tmp','wb')); os.replace(f'{W}/{n}.tmp',f'{W}/outbox/{n}'); os.path.exists(q[0]) and os.remove(q[0]); done+=1; print(time.strftime('%T'),n,len(r),f'{time.time()-t0:.0f}s',flush=True)
    os.path.exists(W+'/ready') and os.remove(W+'/ready'); print('EXIT after',done,'tasks',flush=True)
if __name__=='__main__': main()
