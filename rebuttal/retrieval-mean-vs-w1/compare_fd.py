"""FD of the retrieved hedges' own Beta profiles against correctness: mean-only vs W1.

No rewriting: each retrieved hedge's lexicon Beta is treated as the stated confidence.
Per target, FD is averaged over the top-5 hedges. fd_gap = |that - FD of the target Beta|.
NOT_ATTEMPTED grades count as incorrect, as in the saved runs.
Run from the repo root with the `llm` env python.
"""
from compare_retrieval import *
from scipy.special import betaln, psi
from scipy.stats import wilcoxon

def fd(a, b, y):                       # same formula as lm_conf/post_processing/metrics.py
    p, q = a + y, b + 1 - y
    return (a + b) * (betaln(a, b) - betaln(p, q) + (p - a) * psi(p) + (q - b) * psi(q) - psi(p + q))

T = np.stack([fd(LA, LB, 0.), fd(LA, LB, 1.)], 1)      # lexicon entry x correctness

def cell_fd(f):
    ds, org, m = f.split(BASE + "/")[1].split("/")[:3]
    d = pd.read_pickle(f); y = pd.to_numeric(d.accuracy, errors="coerce").fillna(0).values.astype(int); rows = []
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
        ft = fd(a, b, y); r = dict(dataset=ds, model=m, signal=s, n=len(a), target_fd=ft.mean())
        for k, v in R.items():
            e = T[v, y[:, None]].mean(1); r[f"{k}_fd"] = e.mean(); r[f"{k}_fd_median"] = np.median(e)
            r[f"{k}_fd_gap"] = np.abs(e - ft).mean(); r[f"{k}_kappa_median"] = np.median((LA + LB)[v])
        r["target_kappa_median"] = np.median(a + b); rows.append(r)
    return rows

if __name__ == "__main__":
    fs = sorted(glob.glob(f"{BASE}/*/*/*/calibration_details.pkl"), key=os.path.getsize, reverse=True)
    with Pool(8) as p:
        df = pd.DataFrame(sum(p.imap_unordered(cell_fd, fs, chunksize=1), [])).sort_values(["dataset", "model", "signal"])
    df.to_csv(f"{HERE}/fd_per_cell.csv", index=False); num = list(df.columns[4:])
    S = df.groupby("signal")[num].mean(); S.loc["all"] = df[num].mean(); S.to_csv(f"{HERE}/fd_summary.csv")
    print(len(df), df.n.sum()); print(S.T.round(4).to_string())
    print(df.groupby("dataset")[["target_fd", "mean_fd", "w1_saved_fd", "w1_exact_fd", "mean_fd_gap", "w1_saved_fd_gap"]].mean().round(4).to_string())
    # 12 dataset x model blocks are the independent-ish unit (signals share rows)
    B = df.groupby(["dataset", "model"])[num].mean()
    for q in ("fd", "fd_gap"):
        for k in ("w1_saved", "w1_exact"):
            D = B[f"{k}_{q}"] - B[f"mean_{q}"]; c = df[f"{k}_{q}"] < df[f"mean_{q}"]
            print(q, k, "minus mean: %.4f" % D.mean(), "W1 lower in cells %d/36, blocks %d/12" % (c.sum(), (D < 0).sum()), "wilcoxon p=%.4f" % wilcoxon(D).pvalue)
    print("lexicon FD if wrong/right: median", np.median(T, 0).round(3), "max", T.max(0).round(2), "worst:", [LEX.hedging_word[i] for i in T[:, 0].argsort()[-4:]])
