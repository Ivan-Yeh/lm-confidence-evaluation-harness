"""How similar is the rewrite's confidence profile to what it was meant to express?
W1 distance (integral |CDF difference|, 0-1 scale), |mean gap|, |std gap| between the rewrite's Beta and:
  target   = calibrated target           words = 5 retrieved words, moment-matched to one Beta
Baselines (all against the target, same cell):
  original = the response before RALC    random = another answer's target
  matched  = another answer's target with nearly the same mean (nearest 1% by mean)
  floor    = refit of 9 scores drawn from the target itself: distance expected with perfect preservation
Gemma: means/variances from rebuttal/fd_test only, so no words/original. Run from the repo root."""
import glob, os, sys
sys.path.insert(0, os.getcwd())
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.special import betainc
OUT = os.path.dirname(os.path.abspath(__file__)); GRID = (np.arange(200) + .5) / 200

def ab(m, s):
    m = np.clip(m, 1e-6, 1 - 1e-6); v = np.clip(s**2, 1e-8, m * (1 - m) * .999); k = m * (1 - m) / v - 1
    return np.maximum(m * k, 1e-6), np.maximum((1 - m) * k, 1e-6)
def cdf(p): a, b = ab(*p); return betainc(a[:, None], b[:, None], GRID[None, :]).astype(np.float32)
def cmp(P, FP, R, FR):
    w = np.abs(FP - FR).mean(1)
    return dict(w1=w.mean(), w1_median=np.median(w), within05=(w <= .05).mean(), within10=(w <= .10).mean(),
                mean_gap=np.abs(P[0] - R[0]).mean(), mean_bias=(R[0] - P[0]).mean(), std_gap=np.abs(P[1] - R[1]).mean())

def cell(job):
    ds, m, s, T, R, W, O = job; rng = np.random.default_rng(0); n = len(T[0])
    FT, FR = cdf(T), cdf(R); res = {"target": cmp(T, FT, R, FR)}
    if W is not None: res["words"] = cmp(W, cdf(W), R, FR); res["original"] = cmp(T, FT, O, cdf(O))
    i = rng.permutation(n); res["random"] = cmp((T[0][i], T[1][i]), FT[i], R, FR)
    o = np.lexsort((rng.random(n), T[0])); h = max(3, n // 200); pos = np.empty(n, int); pos[o] = np.arange(n)
    j = pos + rng.integers(1, h + 1, n) * rng.choice([-1, 1], n); j = np.where((j < 0) | (j >= n), 2 * pos - j, j); i = o[j]
    res["matched"] = cmp((T[0][i], T[1][i]), FT[i], R, FR)
    a, b = ab(*T); x = rng.beta(a[:, None], b[:, None], (n, 9)); S = (x.mean(1), x.std(1)); res["floor"] = cmp(T, FT, S, cdf(S))
    return [dict(dataset=ds, model=m, signal=s, n=n, comparison=k, **v) for k, v in res.items()]

if __name__ == "__main__":
    g_ = lambda c: (np.array([float(b.mu) for b in c]), np.array([float(b.sigma) for b in c])); jobs = []
    for f in sorted(glob.glob("/hdd/ivny/direct_qa_in_domain_calibration/*/*/*/calibration_details.pkl")):
        p = f.split("/"); d = pd.read_pickle(f)
        for s in ("lc", "tp", "su"):
            wm = np.array([[float(b.mu) for _, b in w] for w in d[f"calibrated_{s}_hedging_words"]]); ws = np.array([[float(b.sigma) for _, b in w] for w in d[f"calibrated_{s}_hedging_words"]])
            W = (wm.mean(1), np.sqrt((ws**2).mean(1) + wm.var(1)))
            jobs.append((p[-4], p[-2], s, g_(d[f"calibrated_{s}"]), g_(d[f"calibrated_{s}_rewritten_lc"]), W, g_(d["original_lc"])))
    q = pd.read_csv("rebuttal/fd_test/fd_test_mean_variance_data.csv.gz"); q = q[q.model == "google/gemma-4-31B-it"]
    for (ds, s), t in q.groupby(["dataset", "signal"]):
        jobs.append((ds, "gemma-4-31B-it", s, (t.mu_target.values, t.var_target.values**.5), (t.mu_output.values, t.var_output.values**.5), None, None))
    with Pool(8) as pool: c = pd.DataFrame([r for o in pool.imap(cell, jobs) for r in o])
    c.to_csv(f"{OUT}/profile_similarity_per_cell.csv", index=False); num = list(c.columns[5:])
    print("rows (target):", c[c.comparison == "target"].n.sum())
    print("5 models\n", c.groupby("comparison")[num].mean().round(3)); c4 = c[c.model != "gemma-4-31B-it"]
    print("4 models\n", c4.groupby("comparison")[num].mean().round(3))
    for k in ("signal", "dataset", "model"): print(c.pivot_table(index=k, columns="comparison", values="w1").round(3))
    print(c[c.comparison == "target"].groupby("signal")[num].mean().round(3))
    v = c.pivot_table(index=["dataset", "model", "signal"], columns="comparison", values="w1")
    for k in ("random", "matched", "original"): z = v.dropna(subset=[k]); print("target closer than", k, (z.target < z[k]).sum(), "/", len(z))
    print("lc+tp only\n", c[c.signal != "su"].groupby("comparison")[num].mean().round(4))
