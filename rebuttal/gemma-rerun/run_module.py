"""Run a repo module unchanged, but load cached model weights from local folders instead of by hub name.
Usage: run_module.py <module> <args...>"""
import sys,os,json,runpy
sys.path.insert(0,os.getcwd()); HUBS=['/hdd/.cache/huggingface/hub','/mnt/hdd_1/share/huggingface/hub']; ALIAS={'qwen/Qwen3-8B':'Qwen/Qwen3-8B'}
NAMES=['openai/gpt-oss-20b','qwen/Qwen3-8B','meta-llama/Llama-3.1-8B-Instruct','mistralai/Mistral-7B-Instruct-v0.3']
def local(n):
    for h in HUBS:
        r=f"{h}/models--{ALIAS.get(n,n).replace('/','--')}"
        try:
            s=f"{r}/snapshots/{open(r+'/refs/main').read().strip()}"; json.load(open(s+'/config.json'))
            if all(os.path.exists(f'{s}/{x}') for x in set(json.load(open(s+'/model.safetensors.index.json'))['weight_map'].values())): return s
        except OSError: pass
    raise FileNotFoundError(f'no complete local copy of {n}')
MAP={n:local(n) for n in NAMES}
import transformers,vllm
tok=transformers.AutoTokenizer.from_pretrained; transformers.AutoTokenizer.from_pretrained=lambda n,*a,**k: tok(MAP.get(n,n),*a,**k)
init=vllm.LLM.__init__
def patched(self,model,*a,**k): return init(self,MAP.get(model,model),*a,**k)
vllm.LLM.__init__=patched
if __name__=='__main__':
    mod=sys.argv[1]; sys.argv=[mod]+sys.argv[2:]; runpy.run_module(mod,run_name='__main__',alter_sys=True)
