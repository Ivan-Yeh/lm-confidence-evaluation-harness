"""Run a repo module unchanged, with these patches: models load from /hdd/ivny/hf; the `repeat` samples of a prompt are
drawn in one vLLM call (n=repeat); prompts are sent in sorted order so shared prefixes are cached (results keep the original
order); HEAD_ROWS=k keeps only the first k questions. Usage: run_module.py <module> <args...>"""
import sys,os,runpy,traceback
from types import SimpleNamespace as NS
sys.path[:0]=[os.getcwd(),os.path.dirname(os.path.abspath(__file__))]; H='/hdd/ivny/hf/'
MAP={'openai/gpt-oss-20b':H+'gpt-oss-20b','qwen/Qwen3-8B':H+'Qwen3-8B','meta-llama/Llama-3.1-8B-Instruct':H+'Llama-3.1-8B-Instruct','mistralai/Mistral-7B-Instruct-v0.3':H+'Mistral-7B-Instruct-v0.3'}
import transformers,vllm
tok=transformers.AutoTokenizer.from_pretrained; transformers.AutoTokenizer.from_pretrained=lambda n,*a,**k: tok(MAP.get(n,n),*a,**k)
init,chat=vllm.LLM.__init__,vllm.LLM.chat
def p_init(self,model,*a,**k):
    if model not in MAP: print('REFUSED: no local weights for',model,flush=True); os._exit(3)
    self._rep=getattr(sys._getframe(1).f_locals.get('self'),'repeat',1); self._q=[]; self._key=None
    return init(self,MAP[model],*a,**k)
def p_chat(self,messages,sampling_params=None,**k):
    try:
        ix=sorted(range(len(messages)),key=lambda i:messages[i][-1]['content'])
        def run(sp):
            o=chat(self,[messages[i] for i in ix],sampling_params=sp,**k); r=[None]*len(ix)
            for i,x in zip(ix,o): r[i]=x
            return r
        if self._rep<=1: return run(sampling_params)
        key=(len(messages),str(messages[0]),str(messages[-1]))
        if self._q and self._key==key: return self._q.pop(0)
        sp=sampling_params.clone(); sp.n=self._rep; out=run(sp)
        assert all(len(o.outputs)==self._rep for o in out)
        self._key=key; self._q=[[NS(outputs=[o.outputs[i]]) for o in out] for i in range(self._rep)]; return self._q.pop(0)
    except BaseException: traceback.print_exc(); print('FATAL in chat (no silent fallback)',flush=True); os._exit(4)
vllm.LLM.__init__,vllm.LLM.chat=p_init,p_chat
if os.environ.get('HEAD_ROWS'):
    from lm_conf.default_utils.datasets_manager import DatasetsManager as DM
    get=DM.get_dataset; DM.get_dataset=lambda self: get(self).head(int(os.environ['HEAD_ROWS']))
if __name__=='__main__':
    mod=sys.argv[1]; sys.argv=[mod]+sys.argv[2:]; runpy.run_module(mod,run_name='__main__',alter_sys=True)
