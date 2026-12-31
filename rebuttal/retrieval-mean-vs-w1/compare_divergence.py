"""Divergence between retrieved hedges' Betas and the calibrated target Beta (no correctness labels).

fd_style = kappa_target * KL(hedge || target)   (FD with the target as prior, hedge in the posterior's place)
kl_ht    = KL(hedge || target);  kl_th = KL(target || hedge)
Each is averaged over the top-5 hedges per target. KL is heavy-tailed, so medians and
per-target win rates are reported next to means.
Run from the repo root with the `llm` env python.
"""
from compare_retrieval import *
from scipy.special import betaln, psi

def kl(a, b, c, d):                    # KL(Beta(a,b) || Beta(c,d))
    return betaln(c, d) - betaln(a, b) + (a - c) * psi(a) + (b - d) * psi(b) + (c - a + d - b) * psi(a + b)

def cell_kl(f):
    ds, org, m = f.split(BASE + "/")[1].split("/")[:3]; d = pd.read_pickle(f); out = []
    for s in ("lc", "tp", "su"):
        t = d[f"calibrated_{s}"]
        a = np.array([x.alpha_param for x in t]); b = np.array([x.beta_param for x in t])
        order = np.argsort(np.abs(LM[None] - (a / (a + b))[:, None]), axis=1, kind="stable"); sh = order[:, :SHORT]
        W = np.empty(sh.shape, np.float32)
        for i in range(0, len(a), 200):
            c = betainc(a[i:i+200, None], b[i:i+200, None], G[None]).astype(np.float32)
            W[i:i+200] = np.abs(c[:, None] - LC[sh[i:i+200]]).mean(2)
        R = {"mean": order[:, :K],
             "w1_saved": np.array([[IDX[w] for w, _ in h] for h in d[f"calibrated_{s}_hedging_words"]]),
             "w1_exact": np.take_along_axis(sh, np.argsort(W, 1, kind="stable")[:, :K], 1)}
        r = {"cell": f"{ds}/{m}/{s}", "dataset": ds, "signal": s, "kappa_target": a + b}
        for k, v in R.items():
            A, B_ = LA[v], LB[v]; h = kl(A, B_, a[:, None], b[:, None])
            r[f"{k}|fd_style"] = ((a + b)[:, None] * h).mean(1); r[f"{k}|kl_ht"] = h.mean(1)
            r[f"{k}|kl_th"] = kl(a[:, None], b[:, None], A, B_).mean(1)
        out.append(pd.DataFrame(r))
    return pd.concat(out)

if __name__ == "__main__":
    fs = sorted(glob.glob(f"{BASE}/*/*/*/calibration_details.pkl"), key=os.path.getsize, reverse=True)
    with Pool(8) as p:
        df = pd.concat(p.imap_unordered(cell_kl, fs, chunksize=1), ignore_index=True)
    rows = []
    for q in ("fd_style", "kl_ht", "kl_th"):
        for g, x in [("all", df)] + list(df.groupby("signal")):
            for k in ("w1_saved", "w1_exact"):
                M, V = x[f"mean|{q}"], x[f"{k}|{q}"]
                cm = x.groupby("cell")[[f"mean|{q}", f"{k}|{q}"]].median()
                rows.append(dict(divergence=q, signal=g, w1=k, median_mean_only=M.median(), median_w1=V.median(),
                    avg_mean_only=M.mean(), avg_w1=V.mean(), w1_closer=(V < M - 1e-12).mean(), tie=(np.abs(V - M) <= 1e-12).mean(),
                    cells_w1_lower_median=f"{(cm.iloc[:, 1] < cm.iloc[:, 0]).sum()}/{len(cm)}"))
    S = pd.DataFrame(rows); S.to_csv(f"{HERE}/divergence_summary.csv", index=False)
    df.groupby("cell")[[c for c in df if "|" in c]].agg(["median", "mean"]).to_csv(f"{HERE}/divergence_per_cell.csv")
    print(len(df), "bad", int((~np.isfinite(df[[c for c in df if "|" in c]])).sum().sum()), "min", df[[c for c in df if "|" in c]].min().min())
    pd.set_option("display.width", 220); print(S.round(3).to_string())
    print("target kappa quantiles", df.kappa_target.quantile([.05, .25, .5, .75, .95, .99, 1]).round(2).to_dict())
    lo = df.kappa_target < df.kappa_target.median()
    for n, x in (("low-kappa half", df[lo]), ("high-kappa half", df[~lo])):
        print(n, {q: (round(x[f"mean|{q}"].median(), 3), round(x[f"w1_saved|{q}"].median(), 3)) for q in ("fd_style", "kl_ht", "kl_th")})
