"""Spearman correlation of concentration kappa = alpha+beta: calibrated target vs rewrite (5 models),
and used retrieved word vs rewrite (4 models), per cell and per phrase. Run from the repo root."""
import glob, os, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import stats
from words_noise_check import load
from words_vs_rewrite import OUT
if __name__ == "__main__":
    d = pd.read_csv("rebuttal/fd_test/fd_test_mean_variance_data.csv.gz")
    d = d[~d.model.str.contains("120b|235B")]
    def f(t):
        r, p = stats.spearmanr(t.kappa_target, t.kappa_output)
        return pd.Series(dict(n=len(t), rho=r, p=p, pearson_log=np.corrcoef(np.log(t.kappa_target), np.log(t.kappa_output))[0, 1],
                              med_target=t.kappa_target.median(), med_rewrite=t.kappa_output.median()))
    c = d.groupby(["dataset", "model", "signal"]).apply(f).reset_index(); c.to_csv(f"{OUT}/kappa_per_cell.csv", index=False)
    num = ["rho", "pearson_log", "med_target", "med_rewrite"]
    for k in ("signal", "dataset", "model"): print(c.groupby(k)[num].mean().round(3))
    print(c.pivot_table(index="model", columns=["signal", "dataset"], values="rho").round(2).to_string())
    print("ALL", c[num].mean().round(3).to_dict(), "rows", len(d)); l = c[c.signal != "su"]; print("lc+tp", l[num].mean().round(3).to_dict())
    for s, g in c.groupby("signal"): print(s, "sig+", ((g.rho > 0) & (g.p < .05)).sum(), "sig-", ((g.rho < 0) & (g.p < .05)).sum(), "of", len(g))
    fs = sorted(glob.glob("/hdd/ivny/direct_qa_in_domain_calibration/*/*/*/calibration_details.pkl"))
    with Pool(6) as pool: rows = [r for o in pool.map(load, fs, chunksize=1) for r in o]
    w = pd.DataFrame(rows, columns="dataset model signal word wm ws a b rm rs".split())
    w["kw"] = w.a + w.b; w["kr"] = w.rm * (1 - w.rm) / w.rs**2 - 1
    r = w.groupby(["dataset", "model", "signal"]).apply(lambda t: stats.spearmanr(t.kw, t.kr)[0])
    print("used word vs rewrite, per answer:", round(r.mean(), 3), r.groupby("signal").mean().round(3).to_dict(), "positive", (r > 0).sum(), "/", len(r))
    q = w.groupby("word").agg(n=("kr", "size"), kw=("kw", "first"), kr=("kr", "median")); q = q[q.n >= 100]
    bs = [stats.spearmanr(z.kw, z.kr)[0] for z in (q.sample(len(q), replace=True, random_state=i) for i in range(1000))]
    print("per phrase", len(q), round(stats.spearmanr(q.kw, q.kr)[0], 3), np.percentile(bs, [2.5, 97.5]).round(2))
