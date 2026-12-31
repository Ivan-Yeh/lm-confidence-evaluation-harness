"""Standalone GPU worker for hedged_rescore.py: <model folder> <prompts.pkl> <out.pkl>. Four samples per prompt; saves the raw texts."""
import sys,pickle
if __name__=='__main__':
    from vllm import LLM,SamplingParams
    m,f,out=sys.argv[1:]; pr=pickle.load(open(f,'rb')); llm=LLM(model=m,max_model_len=4096,gpu_memory_utilization=.9,trust_remote_code=True)
    o=llm.chat([[{'role':'system','content':''},{'role':'user','content':p}] for p in pr],SamplingParams(temperature=1.,max_tokens=256,n=4),chat_template_kwargs={'enable_thinking':False} if 'Qwen' in m else {'reasoning_effort':'low'},use_tqdm=False)
    pickle.dump([[c.text for c in x.outputs] for x in o],open(out,'wb')); print('saved',len(o),flush=True)
