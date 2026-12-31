"""Retrieval-only summary: overlap, gECE, FD, and W1(target, averaged retrieved profile).

Averaged profile = the 5 retrieved hedge Betas merged into one (as in simulated_run.py).
Every dataset x model x signal cell has equal weight. Needs per_cell.csv, simulated_fd_per_signal.csv
and simulated_ece_per_signal.csv. Run from the repo root, `llm` env.
"""
from simulated_ece import *

def cell_w1(f):
    ds, org, m = f.split(BASE + "/")[1].split("/")[:3]; d = pd.read_pickle(f); rows = []
    for s in ("lc", "tp", "su"):
        _, P = load(f, s, d); r = dict(dataset=ds, model=m, signal=s)
        tot = {"mean": 0., "w1": 0.}; n = len(d)
        for i in range(0, n, 500):
            cdf = lambda k: betainc(P[k][0][i:i+500, None], P[k][1][i:i+500, None], G[None])
            t = cdf("target")
            for k in tot: tot[k] += np.abs(cdf(f"{k}_pooled") - t).mean(1).sum()
        for k in tot: r[f"{k}_w1dist"] = tot[k] / n
        rows.append(r)
    return rows

if __name__ == "__main__":
    fs = sorted(glob.glob(f"{BASE}/*/*/*/calibration_details.pkl"), key=os.path.getsize, reverse=True)
    with Pool(8) as p:
        df = pd.DataFrame(sum(p.imap_unordered(cell_w1, fs, chunksize=1), []))
    key = ["dataset", "model", "signal"]; ren = lambda x, t: x[key + ["mean_pooled", "w1_pooled"]].rename(columns={"mean_pooled": f"mean_{t}", "w1_pooled": f"w1_{t}"})
    df = df.merge(pd.read_csv(f"{HERE}/per_cell.csv")[key + ["w1_saved_overlap", "noise_overlap"]], on=key)
    df = df.merge(ren(pd.read_csv(f"{HERE}/simulated_ece_per_signal.csv"), "gece"), on=key).merge(ren(pd.read_csv(f"{HERE}/simulated_fd_per_signal.csv"), "fd"), on=key)
    assert len(df) == 36
    num = ["w1_saved_overlap", "noise_overlap", "mean_gece", "w1_gece", "mean_fd", "w1_fd", "mean_w1dist", "w1_w1dist"]
    B = df.groupby(["dataset", "model"])[num].mean()
    T = df.groupby("signal")[num].mean(); T.loc["all"] = df[num].mean(); T.loc["std over 12 dataset-models"] = B.std()
    df.to_csv(f"{HERE}/final_per_cell.csv", index=False); T.to_csv(f"{HERE}/final_table.csv")
    pd.set_option("display.width", 220); print(T.round(4).to_string()); print(df.groupby("dataset")[num].mean().round(4).to_string())
    D = B.w1_w1dist - B.mean_w1dist
    print("W1 dist: W1 lower in", (df.w1_w1dist < df.mean_w1dist).sum(), "/36,", (D < 0).sum(), "/12 p=%.4f" % wilcoxon(D).pvalue)
