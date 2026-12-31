"""Is the weak words->rewrite std correlation just noise from ~9 scores per rewrite?
1) Ceiling: draw 9 scores from the used word's own Beta, take their std, correlate with the word's std (per cell).
2) Phrase level: average rewrite std over all rewrites that use a phrase; correlate with the phrase's lexicon std.
Run from the repo root."""
import glob, os, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import numpy as np, pandas as pd
from words_vs_rewrite import used, partial, rho, OUT

def load(f):
    p = f.split("/"); d = pd.read_pickle(f); out = []
    for s in ("lc", "tp", "su"):
        for w, t, r in zip(d[f"calibrated_{s}_hedging_words"], d[f"calibrated_{s}_rewritten_response"], d[f"calibrated_{s}_rewritten_lc"]):
            i = used(w, t)
            if i >= 0:
                b = w[i][1]
                out.append((p[-4], p[-2], s, w[i][0], float(b.mu), float(b.sigma), float(b.alpha_param), float(b.beta_param), float(r.mu), float(r.sigma)))
    return out

if __name__ == "__main__":
    fs = sorted(glob.glob("/hdd/ivny/direct_qa_in_domain_calibration/*/*/*/calibration_details.pkl"))
    with Pool(6) as pool: rows = [r for o in pool.map(load, fs, chunksize=1) for r in o]
    d = pd.DataFrame(rows, columns="dataset model signal word wm ws a b rm rs".split())
    rng = np.random.default_rng(0)
    d["sim"] = rng.beta(d.a.values[:, None], d.b.values[:, None], (len(d), 9)).std(1)
    g = d.groupby(["dataset", "model", "signal"])
    c = pd.DataFrame({"observed": g.apply(lambda t: rho(t.ws, t.rs)), "ceiling_9_scores": g.apply(lambda t: rho(t.ws, t.sim)),
                      "distinct_words": g.word.nunique()})
    print(c.groupby("signal").mean().round(3)); print(c.mean().round(3))
    w = d.groupby("word").agg(n=("rs", "size"), lex_mean=("wm", "first"), lex_std=("ws", "first"), rw_mean=("rm", "mean"), rw_std=("rs", "mean")).reset_index()
    w.to_csv(f"{OUT}/phrase_level.csv", index=False); c.to_csv(f"{OUT}/noise_ceiling_per_cell.csv")
    for k in (1, 30, 100):
        q = w[w.n >= k]
        ctrl = partial(q.lex_std.values, q.rw_std.values, q.lex_mean.values)
        bs = [rho(z.lex_std, z.rw_std) for z in (q.sample(len(q), replace=True, random_state=i) for i in range(1000))]
        print(f"phrases with >={k} uses: {len(q)}  std rho={rho(q.lex_std, q.rw_std):.3f} CI {np.percentile(bs,[2.5,97.5]).round(2)}  mean-controlled={ctrl:.3f}  mean rho={rho(q.lex_mean, q.rw_mean):.3f}")
    q = w[w.n >= 100].sort_values("lex_std"); print(q.round(3).iloc[np.linspace(0, len(q) - 1, 14).astype(int)].to_string(index=False))
