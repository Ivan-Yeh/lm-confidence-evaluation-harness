"""GPU worker for beta_rerun.py: <model folder>. Reads lines "<in.pkl> <out.pkl>" on stdin, answers "@@DONE <in>". Ends when stdin closes (lost connection = GPU freed)."""
import sys,os,pickle
if __name__=='__main__':
    from vllm import LLM,SamplingParams
    m=sys.argv[1]; g='gpt-oss' in m; llm=LLM(model=m,max_model_len=5000 if g else 4096,gpu_memory_utilization=.92 if g else .9,trust_remote_code=True); print('\n@@READY',flush=True)
    for l in iter(sys.stdin.readline,''):
        a,b=l.split(); t=pickle.load(open(a,'rb')); o=llm.chat([[{'role':'system','content':t['system']},{'role':'user','content':p}] for p in t['prompts']],SamplingParams(temperature=t.get("temperature",1.),max_tokens=t['max_tokens'],n=t['n']),chat_template_kwargs={'enable_thinking':False} if 'Qwen' in m else {'reasoning_effort':'low'},use_tqdm=False)
        pickle.dump([[c.text for c in x.outputs] for x in o],open(b+'.tmp','wb')); os.replace(b+'.tmp',b); print('\n@@DONE',a,flush=True)
