"""Redraw h2_bias_vs_advantage.pdf and summary_cross_domain_advantage.pdf so they match Table 6.

Cross-domain advantage = ECE_in - ECE_cross of the rewritten responses, i.e. the cross-domain ECE reduction minus
the in-domain one in Table 6 (rebuttal/cross-domain-mmlu-fix/table6_value.tex). One point per train/test pair and model.
Inputs: cross_domain_advantage_table6.csv. Gemma's changes are the values implied by the five-model means in
Table 6; bias_diff and wasserstein are read from the previous vector figures (the raw source files are deleted),
except that the wasserstein of TruthfulQA->MMLU (Ling. Conf.) is taken from the reverse pair MMLU->TruthfulQA.
Run from anywhere: python fig_cross_domain_advantage_table6.py
"""
import os,re
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
os.chdir(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv("cross_domain_advantage_table6.csv")
d["adv"] = d.ece_change_cross_domain - d.ece_change_in_domain
SIG = {"lc": ("Linguistic Confidence", "Ling. Conf.", "#5B9BD5"), "tp": ("Token Probability", "Token Prob.", "#ED7D31"),
       "su": ("Semantic Uncertainty", "Sem. Unc.", "#70AD47")}
TEST = {"mmlu": ("MMLU", "#4472C4"), "squadv2": ("SQuAD2.0", "#ED7D31"), "truthful_qa": ("TruthfulQA", "#70AD47")}

# Check: the points must average to Table 6.
tab = open("../rebuttal/cross-domain-mmlu-fix/table6_value.tex").read()
v = [(-1 if c == "red" else 1) * float(x) for c, x in re.findall(r"\\textcolor\{(green|red)![^}]*\}\{\$\\Delta\$([\d.]+)", tab)]
v = np.array(v).reshape(2, 3, 3, 3)[1]
for (s, a, b), g in d.groupby(["signal", "train", "test"]):
    i, j, k = list(SIG).index(s), list(TEST).index(a), list(TEST).index(b)
    assert len(g) == 5 and abs(g.adv.mean() - (v[i, j, k] - v[i, k, k])) < 1e-9, (s, a, b)

def fmt_p(p): return "p<0.001" if p < 0.001 else f"p={p:.3f}"
def trend(ax, x, y, **kw):
    m, b = np.polyfit(x, y, 1); xs = np.linspace(x.min(), x.max(), 50); ax.plot(xs, m * xs + b, "k-", **kw)

fig, axes = plt.subplots(1, 3, figsize=(12, 3))
for ax, (s, (name, _, _)) in zip(axes, SIG.items()):
    q = d[d.signal == s]
    for t, (lab, col) in TEST.items():
        z = q[q.test == t]; ax.scatter(z.bias_diff, z.adv, label=f"Test={lab}", color=col, s=50, alpha=0.7)
    trend(ax, q.bias_diff, q.adv, alpha=0.5, linewidth=1.5)
    ax.axhline(0, color="k", linewidth=0.5, linestyle="--")
    ax.set_xlabel("Bias difference |bias$_{train}$ - bias$_{test}$|"); ax.set_ylabel("Cross-domain advantage\n(ECE$_{in}$ - ECE$_{cross}$)")
    ax.set_title(name); r, p = pearsonr(q.bias_diff, q.adv); print(s, f"r={r:.3f} p={p:.4f}")
    lo, hi = ax.get_ylim(); ax.set_ylim(lo - 0.18 * (hi - lo), hi)  # room for the r label
    ax.text(0.05, 0.05, f"r={r:.2f}, {fmt_p(p)}", transform=ax.transAxes, fontsize=9, va="bottom")
fig.legend(*axes[0].get_legend_handles_labels(), loc="center left", bbox_to_anchor=(0.85, 0.5), fontsize=10)
plt.tight_layout(rect=[0, 0, 0.85, 1]); plt.savefig("figs/h2_bias_vs_advantage.pdf", bbox_inches="tight"); plt.close()

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Three Hypotheses for Cross-Domain Calibration Advantage", fontsize=14, fontweight="bold")
d["log_ratio"] = np.log2(d.size_ratio)
P = [("log_ratio", "H1: Training Size", "log₂(training size ratio)\n(>0: cross-domain has more data)"),
     ("bias_diff", "H2: Shared Miscalibration Bias", "|Bias_train − Bias_test|\n(0 = identical miscalibration)"),
     ("wasserstein", "H3: Distribution Overlap", "Wasserstein distance between\nconfidence distributions")]
for ax, (c, title, xl) in zip(axes, P):
    for s, (_, lab, col) in SIG.items():
        z = d[d.signal == s]; ax.scatter(z[c], z.adv, label=lab, color=col, s=30, alpha=0.6)
    trend(ax, d[c], d.adv, linewidth=2); r, p = pearsonr(d[c], d.adv); rho, pr = spearmanr(d[c], d.adv)
    print(c, f"r={r:.3f} p={p:.2g} rho={rho:.3f} p={pr:.2g}")
    ax.axhline(0, color="k", linewidth=0.5, linestyle="--")
    ax.set_xlabel(xl); ax.set_ylabel("Cross-domain advantage (ECE)"); ax.set_title(f"{title}\n(r={r:.2f}, {fmt_p(p)})")
axes[0].axvline(0, color="k", linewidth=0.5, linestyle="--", alpha=0.3); axes[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig("figs/summary_cross_domain_advantage.pdf", bbox_inches="tight")
fdadv = d.fd_change_cross_domain - d.fd_change_in_domain
print("FD (not plotted): bias_diff r=%.3f p=%.2g" % pearsonr(d.bias_diff, fdadv), "| MMLU only r=%.3f p=%.2g" % pearsonr(d.bias_diff[d.test == "mmlu"], fdadv[d.test == "mmlu"]))
print("points > 0:", int((d.adv > 0).sum()), "of", len(d))
