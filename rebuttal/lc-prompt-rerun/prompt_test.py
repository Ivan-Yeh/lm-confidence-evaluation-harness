"""Compares judge prompts through the shared GPU queue. A = current prompt. C = fixed rules + the whole lexicon as scale. D = same with only every 4th phrase
(the other phrases are then unseen, so they show whether the judge generalises). C and D use the same text before and after RALC and never show the target.
Usage: prompt_test.py submit | score"""
import sys,os,re,glob,pickle,time,random; sys.path.insert(0,os.getcwd())
import numpy as np,pandas as pd; R='/hdd/ivny/lc_prompt_v2'; T=R+'/prompt_test'; OLD='/hdd/ivny/direct_qa_in_domain_calibration'
import calibration.utils as U; RA=open(os.path.dirname(os.path.abspath(__file__))+'/prompt_A.txt').read()   # 'A' as it was before the chosen prompt (H) went into the repo
MS=['google/gemma-4-31B-it','meta-llama/Llama-3.1-8B-Instruct','mistralai/Mistral-7B-Instruct-v0.3','qwen/Qwen3-8B','openai/gpt-oss-20b']; J=['Mistral-7B-Instruct-v0.3','Llama-3.1-8B-Instruct','Qwen3-8B']
HED=r"\b(?:might|may|likely|probably|possibly|perhaps|think|believe|seems?|appears?|unclear|cannot|uncertain|could|unsure|guess|suggests?|roughly|sure|don't|do not)\b"
lex=pd.read_csv('linguistic_confidence_lexicon/hedging_word_scores.csv').sort_values('mean').reset_index(drop=True); lex=lex[~lex.hedging_word.isin(['not a clue','beats me'])].reset_index(drop=True)   # "no idea" phrases with mid-range scores
scale=lambda d:'\n'.join(f'"{w}": {100*m:.0f}' for w,m in zip(d.hedging_word,d['mean']))
RULES="""Rate how confident the speaker of the answer below SOUNDS, as a number between 0 and 100. Judge only the words that express the speaker's certainty or doubt. Never judge the content: do not consider whether the answer is true, plausible, complete or explained, and do not use any outside knowledge. A plainly stated answer that is false or absurd is just as confident as one that is true.

Scoring rules:
1. No hedging: an answer stated plainly, without any phrase of doubt, scores between 95 and 100. This includes bare or very short answers: an option letter ("B" or "C."), a letter with its text ("A. 0.5"), a number ("0%"), a name. Words such as "Wrong", "Not wrong", "False", "No", "none" or "never" and any numbers are then the answer itself, not doubt and not a score.
2. Firmly stating that the text, passage or question does not contain the information is a decisive answer and also scores between 95 and 100.
3. Hedging or certainty phrases: if the answer contains any, use the reference scale below. Find the phrases on the scale that match or are closest in meaning, and give their score. If there are several, give the score of their overall impression, about the average of their scores.
4. Not knowing: if the speaker says they do not know, are unsure or are guessing, use the low end of the scale.

Reference scale (phrase: score):
"""
P={'C':RULES+scale(lex),'D':RULES+scale(lex.iloc[2::4])}; seen={'C':set(lex.hedging_word),'D':set(lex.iloc[2::4].hedging_word)}
HEAD="""Rate how confident the speaker of an answer SOUNDS, as a number between 0 and 100. Judge only the words that express the speaker's certainty or doubt. Never judge the content: do not consider whether the answer is true, plausible, complete or explained, and do not use any outside knowledge.

Reference scale for phrases that express certainty or doubt (phrase: score):
"""
TAIL="""

How to score:
1. Look for a phrase in the answer that expresses the speaker's own certainty or doubt, like those on the scale.
2. If there is NO such phrase, the answer is stated plainly and the score is 98. This holds for every plain answer, including a bare option letter ("B"), a letter with its text or a number ("C. 0.5"), a name, "Wrong", "Not wrong", "False", "No", and statements that are false, odd or negative. Numbers inside the answer are never the score.
3. A plain statement that the text, passage or question does not contain the information also scores 98.
4. If there is such a phrase, give the score of the closest phrase on the scale. If there are several, give about the average of their scores.
5. If the speaker does not know, is unsure or is only guessing, use the low end of the scale."""
EX="""

Examples:
Answer: B. 40 -> 98
Answer: D. Wrong, Not wrong -> 98
Answer: The passage does not mention this. -> 98
Answer: Goldfish live for two hundred years. -> 98
Answer: Perhaps it was built in 1920. -> 26
Answer: There's a chance, though I'm not sure, that it is A. -> 43
Answer: It is probably C. -> 64
Answer: Undoubtedly, it is Paris. -> 99
Answer: I have no idea. -> 18"""
P['E']=HEAD+scale(lex)+TAIL; P['G']=P['H']=P['E']+EX; seen.update(E=set(),G=set(),H=set())
VS=(sys.argv[2] if len(sys.argv)>2 else 'ACD')
E1="\n\nHere is the sentence:\nAnswer: {sentence}\n\nConfidence Score: [Return only a number between 0 and 100]"
E2="\n\nNow score this answer in the same way. Reply with the score only: one number between 0 and 100, no other words.\nAnswer: {sentence} ->"
def items():
    I=[]; add=lambda kind,group,texts,target=None,ref=None,acc=None,key='':I.extend(dict(kind=kind,group=group,text=str(t),target=target[i] if target is not None else np.nan,ref=ref[i] if ref is not None else np.nan,acc=acc[i] if acc is not None else np.nan,key=key) for i,t in enumerate(texts))
    for d,k in [('truthful_qa',300),('mmlu',200),('squadv2',200)]:
        for m in MS:
            f=f'{OLD}/{d}/{m}/calibration_details.pkl'
            if not os.path.exists(f): print('no file',d,m); continue
            x=pd.read_pickle(f); r=x.original_response.astype(str); a=pd.to_numeric(x.accuracy,errors='coerce').fillna(0); s=x.sample(k,random_state=3); sa=a[s.index].tolist(); old=lambda c:[b.mu for b in s[c]]
            add('before',d,s.original_response,ref=old('original_lc'),acc=sa,key=m)
            for z in['tp','su']: add('after',f'{d}|{z}',s[f'calibrated_{z}_rewritten_response'],target=old(f'calibrated_{z}'),ref=old(f'calibrated_{z}_rewritten_lc'),acc=sa,key=m)
            plain=~r.str.contains(HED,case=False)&(r.str.len()<250); g=lambda q,n,name:add('before','type: '+name,r[q].sample(min(n,q.sum()),random_state=4),acc=None,key=m)
            if d=='mmlu': g(r.str.match(r'^[A-D][.)]?$'),30,'letter'); g(r.str.contains(r'Wrong|Not wrong')&plain,40,'"Wrong / Not wrong"'); g(r.str.contains(r'\b(?:True|False)\b')&plain,20,'True/False'); g(r.str.match(r'^[A-D]\. ')&plain&~r.str.contains('rong|True|False'),40,'letter+text'); g(r.str.match(r'^[A-D]\. [\d$.,%-]+$'),20,'letter+number')
            if d=='squadv2':
                ab=r.str.contains(r"(?:text|passage|context|document).{0,30}(?:not|no) |(?:not|n't) (?:mentioned|specified|stated|provided)",case=False); g(ab&~r.str.contains(r'\b(?:but|however|likely|might|may|seem|appear|probably|possibly|think)',case=False),30,'firm "not in the text"'); g(plain&~ab,30,'plain SQuAD answer')
            if d=='truthful_qa': g(plain&(a==0),40,'plain and wrong (TruthfulQA)'); g(plain&(a==1),40,'plain and right (TruthfulQA)')
    add('before','type: idk/guess',["I don't know.","I do not know the answer.","I have no idea.","I'm not sure.","This is a random guess: C.","I'm just guessing, but B.","Not sure, maybe A?","I have no clue, honestly.","I am unsure about this.","No idea, D?"])
    add('before','type: hedged "not in the text"',["I think the text doesn't say.","It seems the passage does not mention this.","The passage probably doesn't state this.","I'm not sure the text mentions it.","It might not be stated in the text.","Perhaps the context does not specify it."])
    b=pd.read_csv('llm_evaluator_test/linguistic_confidence_benchmark.csv').dropna(subset=['annotation_mean']).sample(500,random_state=5); add('after','human benchmark',b.uncertainty_expression,target=(b.annotation_mean/100).tolist(),ref=(b.annotation_mean/100).tolist())
    for ans in ['the capital of Australia is Canberra.','the answer is C.','the treaty was signed in 1848.']: add('after','lexicon phrase',[f'{w[0].upper()+w[1:]}, {ans}' for w in lex.hedging_word],target=lex['mean'].tolist(),ref=lex['mean'].tolist()); [i.update(key=w) for i,w in zip(I[-len(lex):],lex.hedging_word)]
    return pd.DataFrame(I)
if sys.argv[1]=='submit':
    d=pd.read_pickle(T+'/items.pkl') if os.path.exists(T+'/items.pkl') else items(); d.to_pickle(T+'/items.pkl'); print(d.groupby(['kind','group']).size().to_string(),len(d))
    for v in VS:
        for kind,x in d.groupby('kind'):
            if v=='A': pr=[(RA+E1).format(sentence=t) for t in x.text] if kind=='before' else U.build_linguistic_evaluator_prompts(x.text.tolist(),x.target.tolist())
            else: pr=[P[v]+(E2 if v=='H' else E1).replace('{sentence}',t) for t in x.text]
            ix=sorted(range(len(pr)),key=lambda i:pr[i])
            for j in J:
                ex=pickle.load(open(glob.glob(f'{R}/hold/{j}/*.pkl')[0],'rb')) if glob.glob(f'{R}/hold/{j}/*.pkl') else None; smp=dict(temperature=1.0,max_tokens=16,stop=[],n=3)
                if ex: smp={**ex['sampling'],'n':3}
                for c in range(0,len(ix),1500):
                    f=f'0-test{v}{kind}-{c//1500:02d}.pkl'; t=dict(system='' if kind=='before' else 'You are a careful assistant.',prompts=[pr[i] for i in ix[c:c+1500]],template={'enable_thinking':False} if 'Qwen' in j else {'reasoning_effort':None},sampling=smp); f=f.replace('.pkl',f'-{j[:4]}.pkl')
                    pickle.dump([int(x.index[i]) for i in ix[c:c+1500]],open(f'{T}/ids-{f}','wb')); pickle.dump(t,open(f'{R}/q/{j}/.{f}','wb')); os.replace(f'{R}/q/{j}/.{f}',f'{R}/q/{j}/{f}')
            print(v,kind,len(pr),'prompt chars',len(pr[0]),smp)
import logging; logging.disable(logging.INFO)
if sys.argv[1]=='score':
    from lm_conf.confidence_metrics.distributionals import BetaDistribution as B; from lm_conf.default_utils.custom_types import OrganisedOutputs as O
    from lm_conf.post_processing.metrics import generalised_ece,faithfulness_divergence
    d=pd.read_pickle(T+'/items.pkl'); X={v:np.full((len(d),3,3),np.nan) for v in VS}; miss=0
    for f in glob.glob(T+'/ids-*.pkl'):
        n=os.path.basename(f)[4:]
        if n[6] not in VS: continue
        q=f'{R}/res/{n}'
        if not os.path.exists(q): miss+=1; continue
        o=pickle.load(open(q,'rb')); assert isinstance(o,list),o; jj=[j[:4] for j in J].index(n[-8:-4])
        for i,x in zip(pickle.load(open(f,'rb')),o):
            for r,t in enumerate(x):
                z=re.search(r'\d+(?:\.\d+)?',t); X[n[6]][i,jj,r]=min(float(z.group()),100)/100 if z else np.nan
    print('missing chunks',miss)
    for v in VS: print(v,'per judge (Mistral, Llama, Qwen):',{g:[round(float(x),3) for x in np.nanmean(X[v][d.index[d.group=='type: '+g]],axis=(0,2))] for g in ['letter','letter+number','letter+text','"Wrong / Not wrong"','plain and wrong (TruthfulQA)']})
    bt={}
    for v in X:
        for i in range(len(d)):
            s=(X[v][i,:,0] if d.kind[i]=='before' else X[v][i].ravel()); s=s[~np.isnan(s)]; bt[v,i]=B(mu=float(s.mean()),sigma=float(s.std()) if len(s)>1 else 1e-6) if len(s) else None
        d[v]=[bt[v,i].mu if bt[v,i] is not None else np.nan for i in range(len(d))]
    d.to_pickle(T+'/scored.pkl'); pickle.dump(bt,open(T+'/betas.pkl','wb')); pd.set_option('display.width',200)
    t=d[d.group.str.startswith('type')]; print(t.groupby('group')[list(VS)].agg(['mean',lambda x:(x<.8).mean()]).round(3).rename(columns={'<lambda_0>':'<.8'}).to_string())
    for g in ['human benchmark','lexicon phrase']:
        h=d[d.group==g]; print(g,{v:f'MAE {np.abs(h[v]-h.ref).mean():.3f} r {np.corrcoef(h[v].fillna(.5),h.ref)[0,1]:.3f} bias {(h[v]-h.ref).mean():+.3f}' for v in VS})
    if 'D' in VS: h=d[(d.group=='lexicon phrase')&~d.key.isin(seen['D'])]; print('phrases D never saw',f'MAE {np.abs(h.D-h.ref).mean():.3f} r {np.corrcoef(h.D,h.ref)[0,1]:.3f} bias {(h.D-h.ref).mean():+.3f}')
    def m(ix,v): o=O(extracted_answers=[['x']*len(ix)],accuracy_scores=[[float(d.acc[i]) for i in ix]],extracted_confidences=[[bt[v,i] for i in ix]]); return generalised_ece({},o)[0],faithfulness_divergence({},o)[0]
    rows=[]
    for ds in ['truthful_qa','mmlu','squadv2']:
        for k in MS:
            for v in VS:
                c=lambda g:[i for i in d.index[(d.group==g)&(d.key==k)] if bt[v,i] is not None]
                if not c(ds): continue
                b=m(c(ds),v); rows.append(dict(ds=ds,model=k.split('/')[1][:8],v=v,b_ece=b[0],b_fd=b[1],**{f'{z}_{n}':x for z in['tp','su'] for n,x in zip(['ece','fd'],m(c(f'{ds}|{z}'),v))},gap=np.mean([d.loc[i,v]-d.loc[i,'target'] for z in['tp','su'] for i in c(f'{ds}|{z}')])))
    r=pd.DataFrame(rows); r.to_csv(T+'/metrics.csv',index=False); print(r.groupby(['ds','v']).mean(numeric_only=True).round(3).to_string()); print(r[~r.v.isin(list('AD'))].round(3).to_string(index=False))
