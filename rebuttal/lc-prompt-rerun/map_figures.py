"""Figures for map_analysis.py (run that first). Written to rebuttal/lc-prompt-rerun/map_analysis/."""
import os,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R='/hdd/ivny/lc_prompt_v2/appendix'; O=os.path.join(os.path.dirname(os.path.abspath(__file__)),'map_analysis'); os.makedirs(O,exist_ok=True)
D=pd.read_csv(R+'/map_analysis_maps.csv'); C=pd.read_csv(R+'/map_analysis.csv')
N={'mmlu':'MMLU','squadv2':'SQuAD','truthful_qa':'TruthfulQA'}; K=dict(zip(N,['#257de0','#f47230','#00b894'])); MK=dict(zip(N,'os^')); S=dict(lc='LC signal',tp='TP signal',su='SU signal')
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#999','axes.labelcolor':'#191919','xtick.color':'#666','ytick.color':'#666','axes.grid':True,'grid.color':'#e8e8e8','axes.axisbelow':True,'pdf.fonttype':42})
def save(f,n): f.savefig(f'{O}/{n}.pdf',bbox_inches='tight'); f.savefig(f'{O}/{n}.png',dpi=170,bbox_inches='tight'); plt.close(f)
I=D[D.train==D.test]
# 1. the maps
f,ax=plt.subplots(1,3,figsize=(10,3.5),sharey=True); x=np.linspace(.5,1,200)
for a,s in zip(ax,S):
    for d in N:
        r=I[(I.test==d)&(I.signal==s)]; y=(1/(1+np.exp(-(r.slope.to_numpy()[:,None]*x+r.intercept.to_numpy()[:,None])))).mean(0)
        a.plot(x,y,color=K[d],lw=2,label=f'map trained on {N[d]}'); a.plot(r.sig_mean.mean(),r.acc.mean(),MK[d],ms=9,color=K[d],mec='white',mew=1.5,label=f'{N[d]} test: mean signal, accuracy')
    a.set_title(S[s],loc='left'); a.set_xlabel('raw signal confidence'); a.set_ylim(.15,.95)
ax[0].set_ylabel('calibrated confidence'); h,l=ax[0].get_legend_handles_labels(); f.legend(h[::2]+h[1::2],l[::2]+l[1::2],ncol=3,loc='upper center',bbox_to_anchor=(.5,.0),frameon=False); f.tight_layout(); save(f,'1_calibration_maps')
# 2. what decides the winner
f,ax=plt.subplots(1,2,figsize=(9.5,4))
for a,(u,v,t,xl,yl) in zip(ax,[('d_gap_acc','d_gece','gECE: closer to the accuracy wins','change in distance from test accuracy','gECE, cross minus in-domain'),('d_gap_fd','d_fd','FD: closer to FD\'s own optimum wins','change in distance from the FD-minimising confidence','FD, cross minus in-domain')]):
    a.axhline(0,color='#999',lw=1); a.axvline(0,color='#999',lw=1)
    for d in N: q=C[C.test==d]; a.scatter(q[u],q[v],s=42,marker=MK[d],color=K[d],edgecolor='white',linewidth=1,label=f'tested on {N[d]}')
    a.set_title(t,loc='left'); a.set_xlabel(xl+'\n(left of 0: cross-domain is closer)'); a.set_ylabel(yl); a.text(.98,.03,'below 0: cross-domain better',transform=a.transAxes,ha='right',color='#666'); a.text(.03,.95,f'r = {np.corrcoef(C[u],C[v])[0,1]:.2f}',transform=a.transAxes,color='#191919')
h,l=ax[0].get_legend_handles_labels(); f.legend(h,l,ncol=3,loc='upper center',bbox_to_anchor=(.5,.0),frameon=False); f.tight_layout(); save(f,'2_what_decides_the_winner')
# 3. the one real win
f,ax=plt.subplots(figsize=(7,2)); q=D[(D.test=='truthful_qa')&(D.signal=='tp')].groupby('train')[['target','out','gece','acc']].mean()
for i,d in enumerate(['squadv2','truthful_qa']):
    r=q.loc[d]; ax.annotate('',(r.out,i),(r.target,i),arrowprops=dict(arrowstyle='-|>',color=K[d],lw=2)); ax.plot(r.target,i,'o',ms=8,color='white',mec=K[d],mew=2); ax.text(r.target-.006,i,f'{r.target:.2f}',ha='right',va='center'); ax.text(r.out+.004,i,f'{r.out:.2f}   gECE {r.gece:.3f}',va='center')
acc=q.acc.mean(); ax.axvline(acc,color='#191919',lw=1,ls='--'); ax.text(acc,1.48,f'accuracy {acc:.2f}',ha='center',va='bottom'); ax.set_yticks(range(2),[f'{N[d]} map'+(' (in-domain)' if d=='truthful_qa' else '') for d in ['squadv2','truthful_qa']]); ax.set_ylim(-.5,1.45); ax.set_xlim(.38,.68); ax.grid(axis='y',visible=False); ax.set_xlabel('mean confidence, TruthfulQA with TP:  map output (circle) → rewritten answer (arrow tip)'); save(f,'3_squad_to_truthfulqa_tp')
