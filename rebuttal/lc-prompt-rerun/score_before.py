"""Score saved original answers with the repo's own LC function (new prompt). Args: <dir with majority_cluster_responses.pkl> <out dir> <dataset>"""
import sys,os,pickle
from hydra import compose,initialize_config_dir
from omegaconf import OmegaConf
from lm_conf.confidence_metrics.distributionals import distributional_linguistic_confidence as f
from lm_conf.default_utils.custom_types import ModelOutputs,PromptCollection
src,out,ds=sys.argv[1:4]; os.makedirs(out,exist_ok=True)
with initialize_config_dir(config_dir=os.path.abspath(f'lm_conf/tasks/{ds}'),version_base=None): cfg=compose(config_name='direct_qa_unified_lc',overrides=['limit=null'])
OmegaConf.set_struct(cfg,False); cfg.cache_path=src; cfg.results_path=out
t=[c[0] if c else '' for c in pickle.load(open(src+'/majority_cluster_responses.pkl','rb'))]
r=f(cfg,[ModelOutputs(output_texts=t)],PromptCollection(questions=['']*len(t)))
assert len(r.extracted_confidences[0])==len(t); pickle.dump(r.extracted_confidences[0],open(out+'/lc.pkl','wb')); print('scored',len(t))
