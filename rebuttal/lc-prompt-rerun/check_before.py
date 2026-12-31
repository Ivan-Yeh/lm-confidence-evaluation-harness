"""'Before' must not depend on the training dataset: compares every finished cross-domain run with the in-domain run of its test dataset, question by question."""
import glob,sys,os,pandas as pd; sys.path.insert(0,os.getcwd()); R='/hdd/ivny/lc_prompt_v2'; bad=n=0; W=[]
for f in sorted(glob.glob(f'{R}/direct_qa_cross_domain_calibration/*/*/*/calibration_details.pkl')):
    p=f.split('/'); d=p[-4].split('--')[1]; m='/'.join(p[-3:-1]); a=pd.read_pickle(f).set_index('question_index'); b=pd.read_pickle(f'{R}/direct_qa_in_domain_calibration/{d}/{m}/calibration_details.pkl').set_index('question_index')
    i=a.index.intersection(b.index); x,y=a.loc[i],b.loc[i]; blank=lambda s:s.fillna('').str.strip().replace('.','')
    k=dict(answer=(blank(x.original_response)!=blank(y.original_response)).sum(),grade=(x.accuracy.astype(float)!=y.accuracy.astype(float)).sum(),**{s:sum((u.mu,u.sigma)!=(v.mu,v.sigma) for u,v in zip(x[f'original_{s}'],y[f'original_{s}'])) for s in['lc','tp','su']})
    e=lambda q:pd.read_csv(q.replace('details.pkl','performance.csv'),index_col='metric')['value'][['original_lc_generalised_ECE','original_lc_faithfulness_divergence']]
    g=(e(f)-e(f'{R}/direct_qa_in_domain_calibration/{d}/{m}/calibration_details.pkl')).abs(); W.append(g.values); n+=1; bad+=sum(k.values())>0
    print(p[-4],p[-2],'shared',len(i),'only cross',len(a)-len(i),'only in',len(b)-len(i),'differences',{u:int(v) for u,v in k.items() if v} or 'none','| gECE gap %.4f FD gap %.4f'%tuple(g))
print(n,'runs checked,',bad,'with differences; largest gap gECE %.4f FD %.4f'%tuple(max(w[j] for w in W) for j in(0,1)))
