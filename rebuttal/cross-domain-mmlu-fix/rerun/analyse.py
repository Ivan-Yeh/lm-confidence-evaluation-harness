"""Saved vs rerun FD / gECE on the same questions. Usage: analyse.py <results.pkl> <out csv>"""
import sys,os
R='/home/ivan/lm-confidence-evaluation-harness'; sys.path[:0]=[R,R+'/rebuttal/grade-change']; os.chdir(R)
import numpy as np,pandas as pd
from rebuild_table import fd,gece
d=pd.read_pickle(sys.argv[1]); ab=lambda v:(np.array([x.alpha_param for x in v],float),np.array([x.beta_param for x in v],float))
K=['train','test','model','signal']; o=[]
for k,g in d.groupby(K,sort=False):
    y=(g.y==1).values.astype(float); r=dict(zip(K,k)); r['n']=len(g); r['acc']=y.mean()
    a,b=ab(g.target); r['mu_target']=(a/(a+b)).mean(); r['fd_target']=fd(a,b,y); r['ge_target']=gece(a,b,y)
    for w,c in (('old','old_lc'),('new','new_lc')):
        if g[c].isna().any(): continue
        a,b=ab(g[c]); r['mu_'+w]=(a/(a+b)).mean(); r['fd_'+w]=fd(a,b,y); r['ge_'+w]=gece(a,b,y)
    r['same_text']=(g.old_text==g.new_text).mean(); r['empty_new']=(g.new_text.str.len()==0).mean(); o.append(r)
o=pd.DataFrame(o); o.to_csv(sys.argv[2],index=False)
I=o[o.train==o.test].set_index(K[1:]); H=o[o.train.str.startswith('platt:')].set_index(K[1:]); C=o[(o.train!=o.test)&~o.train.str.startswith('platt:')].copy()
print('rewrites',len(d),'identical to saved %.3f'%(d.old_text==d.new_text)[d.old_text.notna()].mean(),'empty',int((d.new_text.str.len()==0).sum()))
an=pd.read_csv(R+'/rebuttal/cross-domain-mmlu-fix/rerun/anomalies.csv').set_index(['train']+K[1:])
for m in ('fd','ge'):
    for w in ('old','new'): C[f'{m}_adv_{w}']=[I.loc[(r.test,r.model,r.signal),f'{m}_{w}']-getattr(r,f'{m}_{w}') for r in C.itertuples()]
    C[f'{m}_adv_vs_platt']=[(H.loc[(r.test,r.model,r.signal),f'{m}_new'] if (r.test,r.model,r.signal) in H.index else I.loc[(r.test,r.model,r.signal),f'{m}_new'])-getattr(r,f'{m}_new') for r in C.itertuples()]
    C[f'{m}_sig_adv']=[I.loc[(r.test,r.model,r.signal),f'{m}_target']-getattr(r,f'{m}_target') for r in C.itertuples()]
    f=np.array([an.loc[(r.train,r.test,r.model,r.signal),f'{m}_beat'] for r in C.itertuples()],bool); q=C[f]
    print(f'{m}: anomalies in saved full data {f.sum()} | still beat in-domain: saved, same questions {(q[m+"_adv_old"]>0).sum()} | rerun {(q[m+"_adv_new"]>0).sum()} | rerun, in-domain refit with Platt {(q[m+"_adv_vs_platt"]>0).sum()} | before rewriting {(q[m+"_sig_adv"]>0).sum()} | mean lead saved {q[m+"_adv_old"].mean():.4f} rerun {q[m+"_adv_new"].mean():.4f}')
C.to_csv(sys.argv[2].replace('.csv','_advantage.csv'),index=False)
print(C[K+['acc','mu_target','mu_old','mu_new','fd_adv_old','fd_adv_new','fd_adv_vs_platt','ge_adv_old','ge_adv_new','ge_adv_vs_platt']].round(3).to_string(index=False))
