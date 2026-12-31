"""Simulated RALC run without rewriting: the retrieved hedges ARE the final confidence profile.

For each dataset x model x signal: calibrated target -> top-5 hedges -> one final Beta -> FD vs correctness.
  pooled : the 5 hedge Betas merged into one (equal-weight mixture, moment-matched)
  top1   : the best-ranked hedge's Beta alone
Methods: mean-only vs w1 (hedges the pipeline actually retrieved, saved on disk).
NOT_ATTEMPTED counts as incorrect, as in the saved runs. Run from the repo root, `llm` env.
"""
from compare_retrieval import *
from scipy.special import betaln, psi
from scipy.stats import wilcoxon

def fd(a, b, y):                       # same formula as lm_conf/post_processing/metrics.py
    p, q = a + y, b + 1 - y
    return (a + b) * (betaln(a, b) - betaln(p, q) + (p - a) * psi(p) + (q - b) * psi(q) - psi(p + q))

def pooled(v):
    m = FM[v].mean(1); var = (FS[v] ** 2 + FM[v] ** 2).mean(1) - m ** 2
    k = m * (1 - m) / var - 1
    return m * k, (1 - m) * k

def params(col):
    return np.array([x.alpha_param for x in col]), np.array([x.beta_param for x in col])

def cell_sim(f):
    ds, org, m = f.split(BASE + "/")[1].split("/")[:3]
    d = pd.read_pickle(f); y = pd.to_numeric(d.accuracy, errors="coerce").fillna(0).values; rows = []
    for s in ("lc", "tp", "su"):
        a, b = params(d[f"calibrated_{s}"])
        R = {"mean": np.argsort(np.abs(LM[None] - (a / (a + b))[:, None]), axis=1, kind="stable")[:, :K],
             "w1": np.array([[IDX[w] for w, _ in h] for h in d[f"calibrated_{s}_hedging_words"]])}
        r = dict(dataset=ds, model=m, signal=s, n=len(a), original_lc=fd(*params(d.original_lc), y).mean(), target=fd(a, b, y).mean())
        for k, v in R.items():
            r[f"{k}_pooled"] = fd(*pooled(v), y).mean(); r[f"{k}_top1"] = fd(LA[v[:, 0]], LB[v[:, 0]], y).mean()
        rows.append(r)
    return rows

if __name__ == "__main__":
    fs = sorted(glob.glob(f"{BASE}/*/*/*/calibration_details.pkl"))
    with Pool(6) as p:
        df = pd.DataFrame(sum(p.map(cell_sim, fs, chunksize=1), []))
    df.to_csv(f"{HERE}/simulated_fd_per_signal.csv", index=False)
    num = list(df.columns[4:]); B = df.groupby(["dataset", "model"])[num].mean(); B.to_csv(f"{HERE}/simulated_fd_by_model.csv")
    pd.set_option("display.width", 220)
    print(len(df), "cells"); print(B.round(4).to_string()); print(df.groupby("dataset")[num].mean().round(4).to_string())
    print(df.groupby("signal")[num].mean().round(4).to_string()); print(df[num].mean().round(4).to_string())
    for v in ("pooled", "top1"):
        D = B[f"w1_{v}"] - B[f"mean_{v}"]
        print(v, "w1-mean %.4f" % D.mean(), "W1 lower: signals %d/36, dataset-models %d/12" % ((df[f"w1_{v}"] < df[f"mean_{v}"]).sum(), (D < 0).sum()), "p=%.4f" % wilcoxon(D).pvalue)
