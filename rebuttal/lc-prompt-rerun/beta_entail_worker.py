"""GPU: <model snapshot> <pairs.pkl> <scores.npy>. P(entail) + P(neutral)/2, new answer -> original answer, as figure_inputs.py entail."""
import sys,pickle,numpy as np,torch
from sentence_transformers import CrossEncoder; from scipy.special import softmax
m=CrossEncoder(sys.argv[1],device='cuda',model_kwargs={'torch_dtype':torch.float16}); assert [m.model.config.id2label[i] for i in range(3)]==['contradiction','entailment','neutral']; u=pickle.load(open(sys.argv[2],'rb')); r=[]
for i in range(0,len(u),50000): r.append(softmax(m.predict(u[i:i+50000],batch_size=256,show_progress_bar=False).astype(float),axis=1)); print(i,flush=True)
p=np.concatenate(r); np.save(sys.argv[3],p[:,1]+.5*p[:,2]); print('SAVED',len(p))
