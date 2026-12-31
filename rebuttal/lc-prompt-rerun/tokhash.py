"""Prints a hash of the exact token ids each model sees, to confirm all machines build identical prompts."""
import transformers,hashlib,json,vllm
R=open('rebuttal/lc-prompt-rerun/tok_prompt.txt').read()
for m in ['gpt-oss-20b','Qwen3-8B','Llama-3.1-8B-Instruct','Mistral-7B-Instruct-v0.3']:
    t=transformers.AutoTokenizer.from_pretrained('/hdd/ivny/hf/'+m); h=[]
    for s in ['','You are a careful assistant.']:
        k={'enable_thinking':False} if 'Qwen' in m else {'reasoning_effort':'low'}
        x=t.apply_chat_template([{'role':'system','content':s},{'role':'user','content':R+' "B." naïve – café'}],add_generation_prompt=True,tokenize=True,return_dict=False,**k); h.append((len(x),hashlib.md5(json.dumps(list(x)).encode()).hexdigest()[:8]))
    print(m,h)
