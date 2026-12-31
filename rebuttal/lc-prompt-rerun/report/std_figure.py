"""Response-level confidence standard deviations (fig_response_level_confidence_std_distributions.ipynb) from the rerun: held-out test responses of all
five models and three datasets, Beta distributions re-estimated with the paper's appendix rules. The std is that of the fitted Beta, as before."""
import os, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
import common as C
from multiprocessing import Pool
SIG = {"lc": "Linguistic Confidence", "tp": "Token Probability", "su": "Semantic Uncertainty"}
def one(t):
    x = pd.read_pickle(C.run_dir(C.NEW_ROOT, t[0], t[0], t[1]) + "/calibration_details.pkl"); r = {}
    for s in SIG:
        a, b = (np.array([getattr(z, k) for z in x[f"original_{s}"]], float) for k in ("alpha_param", "beta_param")); r[s] = np.sqrt(a * b / (a + b + 1)) / (a + b)
    return r
if __name__ == "__main__":
    k = [(d, m) for d in C.DATASETS for m in C.MODELS]
    with Pool(8) as p: R = p.map(one, k, chunksize=1)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    for ax, s in zip(axes, SIG):
        v = np.concatenate([r[s] for r in R]); assert np.isfinite(v).all()
        ax.hist(v, bins=40, color="#4C78A8", alpha=.8, edgecolor="white", density=True); ax.axvline(v.mean(), color="red", lw=1.8, alpha=.9, label=f"Mean: {v.mean():.3f}"); ax.legend(loc="upper right", frameon=False, fontsize=8)
        ax.set_title(SIG[s]); ax.set_xlabel("Response-level Standard Deviation"); ax.grid(alpha=.2, linestyle="--")
        print(s, len(v), "mean %.4f median %.4f" % (v.mean(), np.median(v)), "share <.01: %.3f" % (v < .01).mean(), "share >.3: %.3f" % (v > .3).mean(), "by dataset", {d: round(float(np.concatenate([r[s] for q, r in zip(k, R) if q[0] == d]).mean()), 3) for d in C.DATASETS})
    axes[0].set_ylabel("Density"); plt.tight_layout(); fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_new/response_level_confidence_std_distributions.pdf"), dpi=300, bbox_inches="tight")
