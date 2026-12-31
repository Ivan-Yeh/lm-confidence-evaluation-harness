"""Does the spread of the retrieved words carry through to the re-estimated (judge) score of the rewrite?

words  = the 5 retrieved lexicon entries saved with each run; std = average of their 5 stds
used   = the retrieved entry whose text appears in the rewrite (longest match; rows with no match are dropped)
rewrite= calibrated_{s}_rewritten_lc
Spearman per dataset x model x signal cell, then equal-weight averages. 4 models: Gemma's retrieved words are not saved here.
Run from the repo root.
"""
import glob, os, sys, re
sys.path.insert(0, os.getcwd())
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import stats
OUT = os.path.dirname(os.path.abspath(__file__))

def basis(mu):
    r = stats.rankdata(mu) / len(mu)
    return [mu, mu**2, mu**3, np.sqrt(mu * (1 - mu)), r, r**2, r**3]
def partial(x, y, mu):
    X = np.column_stack([np.ones(len(x))] + basis(mu)); X = X / np.maximum(np.abs(X).max(0), 1e-12)
    res = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
    return stats.pearsonr(res(stats.rankdata(x)), res(stats.rankdata(y)))[0]
rho = lambda a, b: stats.spearmanr(a, b)[0]
norm = lambda t: re.sub(r"[^a-z0-9' ]+", " ", str(t).lower().replace("\u2019", "'"))

def used(words, text):
    t = " " + " ".join(norm(text).split()) + " "
    hit = [(len(w), i) for i, (w, _) in enumerate(words) if " " + " ".join(norm(w).split()) + " " in t]
    return max(hit)[1] if hit else -1

def run(f):
    p = f.split("/"); ds, m = p[-4], p[-2]; d = pd.read_pickle(f); out = []
    for s in ("lc", "tp", "su"):
        W = d[f"calibrated_{s}_hedging_words"]; T = d[f"calibrated_{s}"]; R = d[f"calibrated_{s}_rewritten_lc"]
        ws = np.array([[float(b.sigma) for _, b in w] for w in W]); wm = np.array([[float(b.mu) for _, b in w] for w in W])
        ts, tm = (np.array([float(getattr(b, a)) for b in T]) for a in ("sigma", "mu"))
        rs, rm = (np.array([float(getattr(b, a)) for b in R]) for a in ("sigma", "mu"))
        u = np.array([used(w, t) for w, t in zip(W, d[f"calibrated_{s}_rewritten_response"])])
        k = u >= 0; us, um = ws[k, u[k]], wm[k, u[k]]
        a, am = ws.mean(1), wm.mean(1); r, pv = stats.spearmanr(a, rs)
        out.append(dict(dataset=ds, model=m, signal=s, n=len(d), words_rewrite=r, p=pv, words_rewrite_pearson=stats.pearsonr(a, rs)[0],
            words_rewrite_ctrl=partial(a, rs, am), mean_words_rewrite=rho(am, rm),
            target_words=rho(ts, a), target_rewrite=rho(ts, rs),
            match_rate=k.mean(), used_rewrite=rho(us, rs[k]), used_rewrite_ctrl=partial(us, rs[k], um), mean_used_rewrite=rho(um, rm[k]),
            std_words=a.mean(), std_used=us.mean(), std_rewrite=rs.mean()))
    return out

if __name__ == "__main__":
    fs = sorted(glob.glob("/hdd/ivny/direct_qa_in_domain_calibration/*/*/*/calibration_details.pkl"))
    with Pool(6) as pool: c = pd.DataFrame([r for o in pool.map(run, fs, chunksize=1) for r in o])
    c.to_csv(f"{OUT}/words_vs_rewrite_per_cell.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 99)
    print(c.round(3).to_string(index=False)); num = list(c.columns[4:])
    for k in ("signal", "dataset", "model"): print("\n", c.groupby(k)[num].mean().round(3).to_string())
    print("\nALL\n", c[num].mean().round(3).to_string(), "\nrows", c.n.sum())
    for q in ("words_rewrite", "words_rewrite_ctrl", "used_rewrite", "used_rewrite_ctrl"): print(q, "positive cells", (c[q] > 0).sum(), "/", len(c))
    print("sig+", ((c.words_rewrite > 0) & (c.p < .05)).sum(), "sig-", ((c.words_rewrite < 0) & (c.p < .05)).sum())
