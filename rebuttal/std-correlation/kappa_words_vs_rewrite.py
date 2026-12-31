"""Spearman of concentration kappa=alpha+beta: retrieved words vs rewrite, per cell (4 models with saved words).
avg5 = mean kappa of the 5 retrieved words; used = kappa of the word found in the rewrite. Run from the repo root."""
import glob, os, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from words_vs_rewrite import used, OUT
K = lambda b: float(b.alpha_param + b.beta_param)
def run(f):
    p = f.split("/"); d = pd.read_pickle(f); out = []
    for s in ("lc", "tp", "su"):
        W = d[f"calibrated_{s}_hedging_words"]; k = np.array([[K(b) for _, b in w] for w in W]); r = np.array([K(b) for b in d[f"calibrated_{s}_rewritten_lc"]])
        u = np.array([used(w, t) for w, t in zip(W, d[f"calibrated_{s}_rewritten_response"])]); m = u >= 0
        a, pa = spearmanr(k.mean(1), r); b, pb = spearmanr(k[m, u[m]], r[m])
        out.append(dict(dataset=p[-4], model=p[-2], signal=s, n=len(d), avg5=a, p_avg5=pa, used=b, p_used=pb,
                        med_words=np.median(k.mean(1)), med_used=np.median(k[m, u[m]]), med_rewrite=np.median(r)))
    return out
if __name__ == "__main__":
    fs = sorted(glob.glob("/hdd/ivny/direct_qa_in_domain_calibration/*/*/*/calibration_details.pkl"))
    with Pool(6) as pool: c = pd.DataFrame([r for o in pool.map(run, fs, chunksize=1) for r in o])
    c.to_csv(f"{OUT}/kappa_words_per_cell.csv", index=False); num = ["avg5", "used", "med_words", "med_used", "med_rewrite"]
    for g in ("signal", "model", "dataset"): print(c.groupby(g)[num].mean().round(3))
    print(c[num].mean().round(3).to_dict(), c.n.sum())
    for q in ("avg5", "used"): print(q, "sig+", ((c[q] > 0) & (c[f"p_{q}"] < .05)).sum(), "sig-", ((c[q] < 0) & (c[f"p_{q}"] < .05)).sum(), "/", len(c))
