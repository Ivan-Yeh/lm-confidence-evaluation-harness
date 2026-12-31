"""Hedged QA jobs that started before the new judge prompt was chosen still send the old one. convert() swaps it in the queued batch
(the wording is fixed, so the result is exactly build_linguistic_judge_prompt(answer)); every other batch passes unchanged."""
import os,pickle
from lm_conf.confidence_metrics.distributionals import build_linguistic_judge_prompt as new
PRE=open(os.path.dirname(os.path.abspath(__file__))+'/prompt_A.txt').read()+'\n\nHere is the sentence:\nAnswer: '; END='\n\nConfidence Score: [Return only a number between 0 and 100]'
def convert(p):
    if not os.path.basename(p).startswith('3-'): return 0
    t=pickle.load(open(p,'rb'))
    if t['sampling'].get('n',1)>=20 or not t['prompts'] or not t['prompts'][0].startswith(PRE): return 0
    assert all(x.startswith(PRE) and x.endswith(END) for x in t['prompts']),p
    t['prompts']=[new(x[len(PRE):-len(END)]) for x in t['prompts']]; pickle.dump(t,open(p+'.new','wb')); os.replace(p+'.new',p); return len(t['prompts'])
