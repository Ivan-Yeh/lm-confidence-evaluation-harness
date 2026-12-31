"""Generalised ECE for the simulated run (see simulated_run.py): retrieved hedges are the final profile.

Same 10-bin definition as `generalised_ece` in lm_conf/post_processing/metrics.py, but bin
probabilities and within-bin means come from the Beta CDF instead of 1000 random samples.
CIs: paired bootstrap over rows (500 resamples). Run from the repo root, `llm` env.
"""
from simulated_run import *

E = np.linspace(0, 1, 11)

def contrib(a, b, y):                  # per row, per bin: P(bin)*y - E[S; bin];  gECE = sum_m |mean_n|
    p = np.diff(betainc(a[:, None], b[:, None], E[None]), axis=1)
    s = (a / (a + b))[:, None] * np.diff(betainc(a[:, None] + 1, b[:, None], E[None]), axis=1)
    return p * y[:, None] - s

def ece(c):
    return np.abs(c.mean(0)).sum()

def load(f, s, d=None):
    d = pd.read_pickle(f) if d is None else d
    y = pd.to_numeric(d.accuracy, errors="coerce").fillna(0).values
    a, b = params(d[f"calibrated_{s}"])
    vm = np.argsort(np.abs(LM[None] - (a / (a + b))[:, None]), axis=1, kind="stable")[:, :K]
    vw = np.array([[IDX[w] for w, _ in h] for h in d[f"calibrated_{s}_hedging_words"]])
    return y, {"original_lc": params(d.original_lc), "target": (a, b), "mean_pooled": pooled(vm), "w1_pooled": pooled(vw),
               "mean_top1": (LA[vm[:, 0]], LB[vm[:, 0]]), "w1_top1": (LA[vw[:, 0]], LB[vw[:, 0]])}

def cell_ece(f):
    ds, org, m = f.split(BASE + "/")[1].split("/")[:3]; d = pd.read_pickle(f); rng = np.random.default_rng(0); rows = []
    for s in ("lc", "tp", "su"):
        y, P = load(f, s, d); C = {k: contrib(*v, y) for k, v in P.items()}; n = len(y)
        r = dict(dataset=ds, model=m, signal=s, n=n, **{k: ece(c) for k, c in C.items()})
        D = []
        for _ in range(500):
            w = np.bincount(rng.integers(0, n, n), minlength=n) / n
            D.append(np.abs(w @ C["w1_pooled"]).sum() - np.abs(w @ C["mean_pooled"]).sum())
        r["diff_lo"], r["diff_hi"] = np.percentile(D, [2.5, 97.5]); rows.append(r)
    return rows

if __name__ == "__main__":
    fs = sorted(glob.glob(f"{BASE}/*/*/*/calibration_details.pkl"))
    with Pool(6) as p:
        df = pd.DataFrame(sum(p.map(cell_ece, fs, chunksize=1), []))
    df.to_csv(f"{HERE}/simulated_ece_per_signal.csv", index=False)
    num = ["original_lc", "target", "mean_pooled", "w1_pooled", "mean_top1", "w1_top1"]
    B = df.groupby(["dataset", "model"])[num].mean(); B.to_csv(f"{HERE}/simulated_ece_by_model.csv")
    pd.set_option("display.width", 220)
    print(B.round(4).to_string()); print(df.groupby("dataset")[num].mean().round(4).to_string()); print(df.groupby("signal")[num].mean().round(4).to_string()); print(df[num].mean().round(4).to_dict())
    for v in ("pooled", "top1"):
        D = B[f"w1_{v}"] - B[f"mean_{v}"]
        print(v, "w1-mean %.4f" % D.mean(), "W1 lower: signals %d/36, dataset-models %d/12" % ((df[f"w1_{v}"] < df[f"mean_{v}"]).sum(), (D < 0).sum()), "p=%.4f" % wilcoxon(D).pvalue)
    print("pooled cells with 95% CI excluding 0: mean better", (df.diff_lo > 0).sum(), "W1 better", (df.diff_hi < 0).sum())
    # check against the repo metric (sampling based)
    from lm_conf.post_processing.metrics import generalised_ece
    from lm_conf.confidence_metrics.distributionals import BetaDistribution as BD
    from lm_conf.default_utils.custom_types import OrganisedOutputs as O
    f = [x for x in fs if "truthful_qa/meta-llama" in x][0]; y, P = load(f, "su")
    for k in ("original_lc", "mean_pooled", "w1_pooled"):
        a, b = P[k]; mu = a / (a + b); sd = np.sqrt(mu * (1 - mu) / (a + b + 1))
        r = generalised_ece({"n_bootstrap_samples": 1}, O(extracted_confidences=[[BD(i, j) for i, j in zip(mu, sd)]], accuracy_scores=[list(y)]))[0]
        print("check", k, "exact %.4f repo %.4f" % (ece(contrib(a, b, y)), r))
