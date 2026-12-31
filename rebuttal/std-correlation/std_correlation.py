"""Does the std of the calibrated confidence carry through to the rewritten statement?

x = std of calibrated_{s} (target); y = std of calibrated_{s}_rewritten_lc (judges' score of the rewrite).
One correlation per dataset x model x signal cell, then equal-weight averages over cells.
Controls: std depends on the mean (Beta: std = sqrt(mu(1-mu)/(kappa+1))), so we also report rank correlations
after regressing out a flexible function of the target mean, and of both means.
For su, kappa is almost fixed (always 20-21), so std is close to a function of the mean: controlled values = NaN.
Input: row-level table saved by rebuttal/fd_test/fd_test_mean_variance_propagation.py (has Gemma).
Run from the repo root.
"""
import glob, os, sys
sys.path.insert(0, os.getcwd())  # pickles need lm_conf importable
import numpy as np, pandas as pd
from scipy import stats

OUT = os.path.dirname(os.path.abspath(__file__))
PAPER = {"openai/gpt-oss-20b": "gpt-oss-20b", "meta-llama/Llama-3.1-8B-Instruct": "Llama-3.1-8B",
         "qwen/Qwen3-8B": "Qwen3-8B", "mistralai/Mistral-7B-Instruct-v0.3": "Mistral-7B",
         "google/gemma-4-31B-it": "Gemma-4-31B"}
d = pd.read_csv("rebuttal/fd_test/fd_test_mean_variance_data.csv.gz")
d["x"], d["y"] = np.sqrt(d.var_target), np.sqrt(d.var_output)

# check the saved table against the pickles still on disk
worst, n = 0, 0
for f in glob.glob("/hdd/ivny/direct_qa_in_domain_calibration/*/*/*/calibration_details.pkl"):
    p = f.split("/"); ds, m = p[-4], "/".join(p[-3:-1])
    raw = pd.read_pickle(f)
    for s in ("lc", "tp", "su"):
        g = d[(d.dataset == ds) & (d.model == m) & (d.signal == s)].sort_values("row")
        assert len(g) == len(raw), (ds, m, s, len(g), len(raw))
        for col, v in ((f"calibrated_{s}", g.x), (f"calibrated_{s}_rewritten_lc", g.y)):
            worst = max(worst, np.abs(np.array([float(b.sigma) for b in raw[col]]) - v.values).max())
        n += 1
print(f"saved table vs pickles: {n} cells, max |std difference| = {worst:.2e}")

def basis(mu):
    r = stats.rankdata(mu) / len(mu)
    return [mu, mu**2, mu**3, np.sqrt(mu * (1 - mu)), r, r**2, r**3]

def partial(x, y, mus):
    X = np.column_stack([np.ones(len(x))] + [b for m in mus for b in basis(m)])
    X = X / np.maximum(np.abs(X).max(0), 1e-12)
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    res = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
    return stats.pearsonr(res(rx), res(ry))[0]

rows = []
for (ds, m, s), g in d.groupby(["dataset", "model", "signal"]):
    x, y, mt, mo = (g[c].to_numpy() for c in ("x", "y", "mu_target", "mu_output"))
    kfix = np.mean(np.isclose(g.kappa_target, g.kappa_target.median(), rtol=1e-3))
    sr, sp = stats.spearmanr(x, y)
    rows.append(dict(dataset=ds, model=m, signal=s, n=len(g), pearson=stats.pearsonr(x, y)[0], spearman=sr, p=sp,
        spearman_ctrl_target_mean=np.nan if s == "su" else partial(x, y, [mt]),
        spearman_ctrl_both_means=np.nan if s == "su" else partial(x, y, [mt, mo]),
        mean_spearman=stats.spearmanr(mt, mo)[0], std_target=x.mean(), std_rewrite=y.mean(),
        sd_of_std_target=x.std(), sd_of_std_rewrite=y.std(), frac_kappa_at_median=kfix))
c = pd.DataFrame(rows); c["paper_model"] = c.model.isin(PAPER)
c.to_csv(f"{OUT}/per_cell.csv", index=False)
pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 99)
P = c[c.paper_model].assign(model=lambda t: t.model.map(PAPER))
cols = ["pearson", "spearman", "spearman_ctrl_target_mean", "spearman_ctrl_both_means", "mean_spearman", "std_target", "std_rewrite"]
print(P[["dataset", "model", "signal", "n"] + cols + ["p", "frac_kappa_at_median"]].round(3).to_string(index=False))
allr = []
for k in ("signal", "dataset", "model", ["signal", "dataset"], ["signal", "model"]):
    t = P.groupby(k)[cols].mean(); print("\n", t.round(3)); allr.append(t.reset_index().assign(by=str(k)))
print("\nALL paper models\n", P[cols].mean().round(3), "\n+ 2 extra models\n", c[cols].mean().round(3))
for s, g in list(P.groupby("signal")) + [("all", P)]:
    print(s, "cells", len(g), "pos", (g.spearman > 0).sum(), "sig+", ((g.spearman > 0) & (g.p < .05)).sum(),
          "sig-", ((g.spearman < 0) & (g.p < .05)).sum(), "ctrl pos", (g.spearman_ctrl_target_mean > 0).sum())
pd.concat(allr).to_csv(f"{OUT}/summary.csv", index=False)
