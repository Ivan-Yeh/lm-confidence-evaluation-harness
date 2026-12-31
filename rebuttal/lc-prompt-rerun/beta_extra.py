"""Correctness and entailment of the five Direct Beta-Guided runs (beta_rerun.py). Same grader and entailment model as followup.py regrade / figure_inputs.py entail.
grade: gpt-oss-20b grades every distinct rewrite, plus the original answers as a check, on empty GPUs of labs 0, 1, 3 (resumable).
entail_make: writes the pairs for beta_entail_worker.py. report: writes followup/beta_correctness.csv and beta_entailment.csv (one row per cell and run)."""
import sys,os,re,pickle,threading,numpy as np,pandas as pd; sys.path[:0]=['/hdd/ivny/lc_prompt_v2/repo',os.path.dirname(os.path.abspath(__file__))]
import beta_rerun as B; from followup import R,DS,MS,S,questions
BO=B.O; GO=R+'/followup/beta_grade'; EO=R+'/followup/beta_entail'; [os.makedirs(p,exist_ok=True) for p in(GO+'/in',GO+'/rw',EO)]
def cells():   # d, m, s, details, rewrites (answers x 5)
    z=pickle.load(open(BO+'/rewrites_scores.pkl','rb')); n=0; X={}
    for d,m,s,k in z['cells']:
        if (d,m) not in X: X[d,m]=pd.read_pickle(f'{R}/appendix/direct_qa_in_domain_calibration/{d}/{m}/calibration_details.pkl').reset_index(drop=True)
        assert len(X[d,m])==k; yield d,m,s,X[d,m],z['rewrites'][n:n+k]; n+=k
def grade_keys():
    u=set()
    for d,m,s,x,T in cells(): ix=x.question_index.tolist(); u|={(d,i,c) for i,r in zip(ix,T) for c in r}; u|={(d,i,str(o)) for i,o in zip(ix,x.original_response)}
    return sorted(u)
def grade():
    if not os.path.exists(GO+'/keys.pkl'):
        os.chdir(R+'/repo'); g=re.search(r'grading_prompt = f"""(.*?)"""\.strip\(\)',open('lm_conf/post_processing/grader.py').read(),re.S).group(1)
        g=g.replace('{"" if predicted_answer is None else predicted_answer}','\0P').replace('{question}','\0Q').replace('{correct_answer}','\0C'); assert '{' not in g and g.count('\0')==3
        K=grade_keys(); q={d:questions(d) for d in DS}; P=[re.sub('\0([QCP])',lambda z:{'Q':str(q[d][0][i]),'C':str(q[d][1][i]),'P':t}[z.group(1)],g).strip() for d,i,t in K]
        [B.put(f'{GO}/in/g{k}.pkl',dict(system='',temperature=0.,max_tokens=512,n=1,prompts=P[k::B.PARTS])) for k in range(B.PARTS)]; B.put(GO+'/keys.pkl',K); print(len(K),'distinct answers to grade',flush=True)
    B.O=GO; B.J=[]; B.after=lambda k:None; T=[threading.Thread(target=B.slot,args=x) for x in [(3,1),(3,2),(3,3),(0,1),(0,2),(0,3),(1,0)]]; [t.start() for t in T]; [t.join() for t in T]; ok=B.finished(); B.log('ALL FINISHED' if ok else 'INCOMPLETE'); sys.exit(not ok)
def entail_make():
    u={(c,str(o)) for *_,x,T in cells() for o,r in zip(x.original_response,T) for c in r}; u=sorted(u,key=lambda p:len(p[0])+len(p[1])); B.put(EO+'/pairs.pkl',u); print(len(u),'pairs')
def report():
    K=pickle.load(open(GO+'/keys.pkl','rb')); o=np.empty(len(K),object)
    for k in range(B.PARTS): o[k::B.PARTS]=[t[0].split('assistantfinal')[-1].strip().upper() for t in pickle.load(open(f'{GO}/rw/{k}.pkl','rb'))]
    v={k:(1 if z in('A','CORRECT') else 0 if z in('B','INCORRECT') else 'NA' if z in('C','NOT_ATTEMPTED') else None) for k,z in zip(K,o)}
    e=dict(zip(pickle.load(open(EO+'/pairs.pkl','rb')),np.load(EO+'/scores.npy'))) if os.path.exists(EO+'/scores.npy') else None; C=[]; E=[]; chk=[]
    for d,m,s,x,T in cells():
        r=pd.read_pickle(f'{R}/followup/regrade/{d}/{m}.pkl'); ix=x.question_index.tolist(); assert r.question_index.tolist()==ix; y=r.original.eq(1).to_numpy()
        if s=='lc': chk.append((d,m,np.mean([v[d,i,str(t)]==a for i,t,a in zip(ix,x.original_response,r.original)])))
        for j in range(B.RUNS):
            g=[v[d,i,t] for i,t in zip(ix,T[:,j])]; w=np.array([z==1 for z in g]); C.append(dict(dataset=d,model=m,method='beta_guided_'+s,run=j+1,n=len(x),change=(y!=w).mean(),correct_to_incorrect=(y&~w).mean(),incorrect_to_correct=(~y&w).mean(),accuracy_original=y.mean(),accuracy_after=w.mean(),grader_self_change=(y!=r.saved.eq(1)).mean(),unread=np.mean([z is None for z in g])))
            if e: E.append(dict(dataset=d,model=m,method='beta_guided_'+s,run=j+1,n=len(x),score=np.mean([e[t,str(q)] for t,q in zip(T[:,j],x.original_response)])))
    print('same grade as before on the original answers:\n',pd.DataFrame(chk,columns=['d','m','same']).pivot(index='m',columns='d',values='same').round(4)); C=pd.DataFrame(C); C.to_csv(R+'/followup/beta_correctness.csv',index=False)
    print(C.groupby(['dataset','run'])[['change','correct_to_incorrect','incorrect_to_correct','unread']].mean().groupby('dataset').agg(['mean','std']).round(5).to_string())
    if e: E=pd.DataFrame(E); E.to_csv(R+'/followup/beta_entailment.csv',index=False); w=E.groupby('run').apply(lambda t:np.average(t.score,weights=t.n),include_groups=False); print('entailment by run',w.round(4).tolist(),'mean',w.mean(),'sd',w.std())
if __name__=='__main__': dict(grade=grade,entail_make=entail_make,report=report)[sys.argv[1]]()
