"""Why is FD higher with W1 retrieval? Split by correctness; swap mean/kappa between methods.
Run from the repo root, `llm` env."""
from simulated_ece import *

def cell_why(f):
    ds, org, m = f.split(BASE + "/")[1].split("/")[:3]; d = pd.read_pickle(f); rows = []
    for s in ("lc", "tp", "su"):
        y, P = load(f, s, d); X = {k: (P[p][0] / sum(P[p]), sum(P[p])) for k, p in (("mean", "mean_pooled"), ("w1", "w1_pooled"), ("target", "target"))}
        F = lambda mu, k: fd(mu * k, (1 - mu) * k, y)
        r = dict(dataset=ds, model=m, signal=s, acc=y.mean())
        for k, (mu, kap) in X.items():
            v = F(mu, kap); r.update({f"{k}_fd": v.mean(), f"{k}_fd_right": v[y == 1].mean(), f"{k}_fd_wrong": v[y == 0].mean(), f"{k}_mu": mu.mean(), f"{k}_kappa_med": np.median(kap)})
        r["W1mean_MEANkappa"] = F(X["w1"][0], X["mean"][1]).mean(); r["MEANmean_W1kappa"] = F(X["mean"][0], X["w1"][1]).mean()
        dv = F(*X["w1"]) - F(*X["mean"]); hi = X["target"][0] >= .7
        r["gap_from_target_mu>=.7"] = dv[hi].sum() / len(y); r["gap_from_target_mu<.7"] = dv[~hi].sum() / len(y); r["share_mu>=.7"] = hi.mean()
        rows.append(r)
    return rows

if __name__ == "__main__":
    with Pool(6) as p:
        df = pd.DataFrame(sum(p.map(cell_why, sorted(glob.glob(f"{BASE}/*/*/*/calibration_details.pkl")), chunksize=1), []))
    df.to_csv(f"{HERE}/why_fd.csv", index=False); n = df.columns[3:]
    T = df.groupby("signal")[list(n)].mean(); T.loc["all"] = df[n].mean(); print(T.T.round(4).to_string())
    print("cells: W1 higher when right %d, when wrong %d; W1 mean higher %d; W1 kappa higher %d" % ((df.w1_fd_right > df.mean_fd_right).sum(), (df.w1_fd_wrong > df.mean_fd_wrong).sum(), (df.w1_mu > df.mean_mu).sum(), (df.w1_kappa_med > df.mean_kappa_med).sum()))
