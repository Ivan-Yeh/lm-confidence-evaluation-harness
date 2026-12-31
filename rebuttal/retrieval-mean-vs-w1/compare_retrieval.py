"""Mean-only vs Wasserstein-1 hedge retrieval: same words? similar confidence?

CPU only, retrieval only (no rewriting). Targets are all saved in-domain
calibrated signals. Every method returns top-5 from the 143-entry lexicon:
  mean     : smallest |lexicon mean - target mean| (the pipeline's own stage 1)
  w1_saved : what the pipeline retrieved (30 nearest means, then 300-sample MC W1)
  w1_exact : same shortlist, W1 by numerical integration of |CDF difference|
  w1_full  : exact W1 over the whole lexicon (no mean shortlist)
  w1_rerun : fresh run of the pipeline retriever on a subsample (MC noise floor)
Run from the repo root with the `llm` env python. Writes CSVs next to this file.
"""
import glob, os, sys
from multiprocessing import Pool
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np, pandas as pd
from scipy.special import betainc

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from linguistic_confidence_lexicon.linguistic_calibrator import find_closest_hedging_words

BASE = "/hdd/ivny/direct_qa_in_domain_calibration"
K, SHORT, N_RERUN = 5, 30, 60
LEX = pd.read_csv(f"{ROOT}/linguistic_confidence_lexicon/hedging_word_scores.csv").dropna().reset_index(drop=True)
LA, LB = LEX.alpha_param.clip(1e-4).values, LEX.beta_param.clip(1e-4).values
LM = LEX["mean"].values                       # score mean, used by the pipeline shortlist
FM = LA / (LA + LB); FS = np.sqrt(FM * (1 - FM) / (LA + LB + 1))   # fitted Beta mean / std
IDX = {w: i for i, w in enumerate(LEX.hedging_word)}
G = (np.arange(1000) + .5) / 1000
LC = betainc(LA[:, None], LB[:, None], G[None]).astype(np.float32)

def overlap(a, b):
    return (a[:, :, None] == b[:, None, :]).any(2).mean(1)

def cell(f):
    ds, org, m = f.split(BASE + "/")[1].split("/")[:3]
    d = pd.read_pickle(f); rng = np.random.default_rng(0); rows = []
    for s in ("lc", "tp", "su"):
        t = d[f"calibrated_{s}"]
        a = np.array([x.alpha_param for x in t]); b = np.array([x.beta_param for x in t])
        tm = a / (a + b); ts = np.sqrt(tm * (1 - tm) / (a + b + 1)); n = len(a)
        order = np.argsort(np.abs(LM[None] - tm[:, None]), axis=1, kind="stable")
        W = np.empty((n, len(LEX)), np.float32)
        for i in range(0, n, 200):
            c = betainc(a[i:i+200, None], b[i:i+200, None], G[None]).astype(np.float32)
            for j in range(len(LEX)):
                W[i:i+200, j] = np.abs(c - LC[j]).mean(1)
        sh = order[:, :SHORT]
        R = {"mean": order[:, :K],
             "w1_saved": np.array([[IDX[w] for w, _ in h] for h in d[f"calibrated_{s}_hedging_words"]]),
             "w1_exact": np.take_along_axis(sh, np.argsort(np.take_along_axis(W, sh, 1), 1, kind="stable")[:, :K], 1),
             "w1_full": np.argsort(W, 1, kind="stable")[:, :K]}
        sub = rng.choice(n, min(N_RERUN, n), replace=False)
        rr = np.array([[IDX[w] for w in find_closest_hedging_words(a[i], b[i], LEX.assign(alpha_param=LA, beta_param=LB), top_k=K).hedging_word] for i in sub])
        r = dict(dataset=ds, model=m, signal=s, n=n, target_mean=tm.mean(), target_std=ts.mean(),
                 noise_overlap=overlap(rr, R["w1_saved"][sub]).mean(), noise_top1=(rr[:, 0] == R["w1_saved"][sub][:, 0]).mean(),
                 noise_conf_gap=np.abs(FM[rr].mean(1) - FM[R["w1_saved"][sub]].mean(1)).mean())
        for k, v in R.items():
            r[f"{k}_conf"] = FM[v].mean(); r[f"{k}_std"] = FS[v].mean()
            r[f"{k}_mean_err"] = np.abs(FM[v].mean(1) - tm).mean()
            r[f"{k}_std_err"] = np.abs(FS[v].mean(1) - ts).mean()
            r[f"{k}_w1"] = np.take_along_axis(W, v, 1).mean()
            if k != "mean":
                r[f"{k}_overlap"] = overlap(R["mean"], v).mean()
                r[f"{k}_top1"] = (R["mean"][:, 0] == v[:, 0]).mean()
                g = np.abs(FM[R["mean"]].mean(1) - FM[v].mean(1))
                r[f"{k}_conf_gap"] = g.mean(); r[f"{k}_conf_gap_p95"] = np.percentile(g, 95)
        rows.append(r)
    return rows

if __name__ == "__main__":
    fs = sorted(glob.glob(f"{BASE}/*/*/*/calibration_details.pkl"), key=os.path.getsize, reverse=True)
    with Pool(min(8, max(1, os.cpu_count() // 2))) as p:
        df = pd.DataFrame(sum(p.imap_unordered(cell, fs, chunksize=1), []))
    df = df.sort_values(["dataset", "model", "signal"]); df.to_csv(f"{HERE}/per_cell.csv", index=False)
    num = df.columns[4:]
    S = df.groupby("signal")[list(num)].mean(); S.loc["all"] = df[num].mean()   # cells weighted equally
    S.to_csv(f"{HERE}/summary.csv")
    pd.set_option("display.width", 200); print("cells", len(df), "targets", df.n.sum(), "lexicon", len(LEX)); print(S.T.round(4).to_string())
    print(df.groupby("dataset")[["w1_saved_overlap", "w1_exact_overlap", "noise_overlap", "w1_saved_conf_gap"]].mean().round(3))
    print("max |score mean - fitted mean| in lexicon", np.abs(LM - FM).max().round(3), "lexicon std range", FS.min().round(3), FS.max().round(3))
