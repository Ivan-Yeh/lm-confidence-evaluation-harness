"""Rebuild the LC-dependent figures of paper_materials/figs from the re-scored results, in the notebooks' style.

New results:  python charts.py
Test on old:  python charts.py --root /hdd/ivny --allow-partial --out out/old_data_test

Every file in paper_materials/figs, and whether this script rebuilds it, is listed in FIGURES (printed on each run).
"""
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import gaussian_kde, pearsonr, spearmanr, wasserstein_distance
import common as C

FIGURES = """Rebuilt here:
  calibration_performance_baselines_comparison  fig_calibration_performance_baseline_comparison.ipynb. Hedged QA bars only if
                                                all models have re-scored Hedged QA; entailment panel only with --entailment-csv
  in_domain_calibration_chg                     fig_in_domain_calibration_chg.ipynb
  in_domain_reliability_diagrams_{mmlu,squad2.0,truthfulqa}   fig_in_domain_reliability_diagrams.ipynb
  signal_linguistic_confidence_propagation      fig_signal_linguistic_confidence_propagation.ipynb
  signal_beta_linguistic_confidence_propagation fig_signal_beta_linguistic_confidence_propagation.ipynb
  h2_bias_vs_advantage, summary_cross_domain_advantage   fig_cross_domain_advantage_table6.py
  h2_miscalibration_bias                        fig_cross_domain_advantage_investigation.ipynb
Depends on LC scores, cannot be rebuilt:
  retrieval_top_k_ablation_results              the top-k ablation rewrites were not re-scored with the new judge prompt
  response_level_confidence_std_distributions   needs LC/TP/SU of every question (all 100%); those runs were deleted for the four
                                                local models, and the regenerated 30% has dummy TP/SU values
  llm_vs_human_scatter, bland_altman, per_expr_effect_size_pval, annotated_vs_llm_scores_boxplots
                                                judge scores of the human-rated phrases were not redone with the new prompt
Not affected:
  hedging_word_beta_distributions               the lexicon, unchanged in the re-run (it was scored with the old prompt)
  fd_ablation_theoretical_fixed_{conc,mean}     theory only"""

DS = {"mmlu": "MMLU", "squadv2": "SQuAD2.0", "truthful_qa": "TruthfulQA"}
SIG = {"lc": "Linguistic Confidence", "tp": "Token Probability", "su": "Semantic Uncertainty"}
SHORT = {"lc": "Ling. Conf.", "tp": "Token Prob.", "su": "Sem. Unc."}
DS_COL = {"mmlu": "#4472C4", "squadv2": "#ED7D31", "truthful_qa": "#70AD47"}
SIG_COL = {"lc": "#5B9BD5", "tp": "#ED7D31", "su": "#70AD47"}
TOTAL = {"mmlu": 14042, "squadv2": 11873, "truthful_qa": 817}            # questions per dataset
CHG_WEIGHT = {"mmlu": 14000, "squadv2": 11900, "truthful_qa": 817}       # weights of the in-domain change notebook
TEST_ROWS = {"mmlu": 9829, "squadv2": 8311, "truthful_qa": 571}          # weights of the baseline comparison figure
IN = [(d, d) for d in C.DATASETS]


def save(a, fig, stem, models):
    lab = C.label(a, models)
    if lab: fig.text(0.5, 1.01, lab, ha="center", va="bottom", color="red", fontsize=7)
    f = os.path.join(a.out, C.name(a, stem, models) + ".pdf")
    fig.savefig(f, dpi=300, bbox_inches="tight"); plt.close(fig); print("wrote", f)


def weighted(P, m, key, w):
    return np.average([P[d, d, m][key] for d in C.DATASETS], weights=[w[d] for d in C.DATASETS])


def fig_change(a, P, models):
    order = sorted(models, key=lambda m: C.MODELS[m])
    color = {m: plt.colormaps["tab10"](i / len(order)) for i, m in enumerate(order)}
    fig, axes = plt.subplots(2, 3, figsize=(6, 3), sharey=True)
    top = 0
    for r, space in enumerate(["Signal Space", "Linguistic Space"]):
        for ax, s in zip(axes[r], C.SIGNALS):
            src, dst = (f"original_{s}", f"calibrated_{s}") if r == 0 else ("original_lc", f"calibrated_{s}_rewritten_lc")
            X = []
            for m in order:
                (x0, y0), (x1, y1) = [[weighted(P, m, f"{c}_{v}", CHG_WEIGHT) for v in C.METRICS.values()] for c in (src, dst)]
                X += [x0, x1]; top = max(top, y0, y1)
                ax.scatter(x0, y0, color=color[m], s=25, alpha=0.7, zorder=3); ax.scatter(x1, y1, color=color[m], s=25, alpha=0.95, zorder=3)
                ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.1, alpha=0.75, color=color[m]))
            pad = (max(X) - min(X)) * 0.08 or 1e-6
            ax.set_xlim(min(X) - pad, max(X) + pad); ax.grid(alpha=0.25); ax.tick_params(labelsize=7)
            if r == 0: ax.set_title(SIG[s], fontsize=9)
            else: ax.set_xlabel("Faithfulness Divergence", fontsize=8)
        axes[r, 0].set_ylabel(f"{space}\nGeneralised ECE", fontsize=8)
    axes[0, 0].set_ylim(0, top * 1.08)
    fig.legend(handles=[mpatches.Patch(color=color[m], label=C.MODELS[m]) for m in order], title="Model", title_fontsize=8, fontsize=7,
               loc="center left", bbox_to_anchor=(0.84, 0.5), framealpha=0.9, edgecolor="#cccccc")
    fig.tight_layout(rect=[0, 0, 0.86, 1]); save(a, fig, "in_domain_calibration_chg", models)


def smooth(x, y, n=160, w=9):
    if len(x) < 3: return x, y
    dx = np.linspace(x.min(), x.max(), n); k = np.hanning(w); k /= k.sum()
    return dx, np.convolve(np.pad(np.interp(dx, x, y), w // 2, mode="edge"), k, mode="valid")


def fig_reliability(a, P, D, models):
    cols = [("original_lc", "Original")] + [(f"calibrated_{s}_rewritten_lc", f"Calibrated {s.upper()} as Signal") for s in C.SIGNALS]
    edges = np.linspace(0, 1, 11); mid = (edges[:-1] + edges[1:]) / 2
    for d in C.DATASETS:
        fig, axes = plt.subplots(len(models), 4, figsize=(7, max(1.75 * len(models), 3)), squeeze=False, sharex=True, sharey=True, constrained_layout=True)
        for r, m in enumerate(models):
            q = D[d, m]
            for ax, (c, title) in zip(axes[r], cols):
                al, be, y = q[c + "_alpha"], q[c + "_beta"], q["accuracy"]
                ok = np.isfinite(al) & np.isfinite(be) & (al > 0) & (be > 0); mu, y = (al / (al + be))[ok], y[ok]
                ax.plot([0, 1], [0, 1], "--", color="gray", alpha=0.7, linewidth=1)
                b = np.clip(np.digitize(mu, edges) - 1, 0, 9); u = np.unique(b)
                x, acc = mid[u], np.array([y[b == i].mean() for i in u])
                ax.plot(*smooth(x, acc), "-", color="black", lw=1.2); ax.plot(x, acc, "o", color="black", markersize=2.5, alpha=0.85)
                if mu.std() > 0:
                    g = np.linspace(0, 1, 300); k = gaussian_kde(mu)(g); z = ax.inset_axes([0, 0, 1, 0.12])
                    z.plot(g, k, color="#1f77b4", lw=1); z.fill_between(g, k, alpha=0.25, color="#1f77b4", linewidth=0); z.set_xlim(0, 1); z.axis("off")
                ax.text(0.03, 0.97, f"ECE={P[d, d, m][c + '_generalised_ECE']:.3f}", transform=ax.transAxes, va="top", fontsize=7)
                ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(True, linestyle=":", alpha=0.45); ax.set_title(title, fontsize=8); ax.set_xlabel("Mean Confidence", fontsize=8)
            axes[r, 0].set_ylabel(f"{C.MODELS[m]}\nAccuracy", fontsize=8)
        save(a, fig, f"in_domain_reliability_diagrams_{DS[d].lower()}", models)


def binned_spearman(x, y, n_bins=5000):
    """The notebooks' rho: Spearman between means of up to 5,000 equal-count bins, not between single responses."""
    g = pd.DataFrame({"x": x, "y": y}).groupby(pd.qcut(x, q=n_bins, duplicates="drop", labels=False)).mean()
    return spearmanr(g.x, g.y)[0]


def fig_propagation(a, D, models, kind, stem):
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9)); rho = {}
    for ax, s in zip(axes, C.SIGNALS):
        x, y = (np.concatenate([D[d, m][c] for d in C.DATASETS for m in models]) for c in (f"calibrated_{s}_mu", f"calibrated_{s}_{kind}_lc_mu"))
        ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]; rho[s] = binned_spearman(x, y)
        print(f"  {kind} {s}: rho over bins {rho[s]:.3f}, over single responses {spearmanr(x, y)[0]:.3f}, n={len(x)}")
        hb = ax.hexbin(x, y, gridsize=35, extent=(0, 1, 0, 1)); ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("Signal Confidence Mean"); ax.set_ylabel("Linguistic Confidence Mean")
        ax.set_title(f"{SIG[s]}\nSignal Propagation", fontsize=11)
        ax.text(0.05, 0.95, rf"$\rho$ = {rho[s]:.3f}", transform=ax.transAxes, va="top", color="white")
        fig.colorbar(hb, ax=ax).set_label("Count")
    fig.tight_layout(); save(a, fig, stem, models)
    return float(np.mean(list(rho.values())))


def fig_baselines(a, P, H, models, rho):
    O, G, B, R = "Original\nDirect QA", "Hedged\nQA", "Direct\nBeta-\nGuided", "RALC\n(Ours)"
    color = {O: "#9ECAE1", G: "#D6AB6B", B: "#8D6098", R: "#578D69"}
    q = C.run_means()  # five-run averages for every method
    w = [TEST_ROWS[d] for d in C.DATASETS]; avg = lambda ks, v: float(np.mean([np.average([q.loc[(d, m, k), v] for d in C.DATASETS], weights=w) for m in models for k in ks]))
    hedged = all((d, m) in H for d in C.DATASETS for m in models)
    if not hedged: print("  Hedged QA bars left out: not re-scored for every model")
    panels = []
    if a.entailment_csv:
        e = pd.read_csv(a.entailment_csv, index_col="name")["score"]
        panels.append(("Mean Entailment Score\n(Higher the Better)", "Score", {G: e["hedged_qa"], B: e["beta_guided"], R: e["ralc"]}))
    else: print("  Entailment panel left out: no --entailment-csv (needs an NLI model over the new rewrites)")
    panels.append(("Confidence\nCross-Space Correlation\n(Higher the Better)", "Correlation $\\rho$", {B: rho["beta_guided"], R: rho["rewritten"]}))
    for k, n in (("fd", "Faithfulness Divergence"), ("ece", "Generalised ECE")):
        v = {"fd": "fd", "ece": "gece"}[k]; h = {O: avg(["original"], v)}
        if hedged: h[G] = avg(["hedged_qa"], v)
        h[B] = avg([f"beta_guided_{s}" for s in C.SIGNALS], v); h[R] = avg([f"ralc_{s}" for s in C.SIGNALS], v)
        panels.append((f"Mean {n}\n(Lower the Better)", n, h))
    n = [len(p[2]) for p in panels]
    fig, axes = plt.subplots(1, len(panels), figsize=(max(8, 10 * sum(n) / 13), 3), gridspec_kw={"width_ratios": n})
    for ax, (title, yl, v) in zip(axes, panels):
        ax.bar(list(v), list(v.values()), color=[color[k] for k in v], edgecolor="black", linewidth=0.5, alpha=0.9, width=0.56, zorder=3)
        top = max(v.values()); off = max(top * 0.03, 0.012); ax.set_ylim(0, max(ax.get_ylim()[1], top + 5 * off))
        for i, x in enumerate(v.values()): ax.text(i, x + off, f"{x:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.set_title(title, fontsize=10); ax.set_ylabel(yl, fontsize=9); ax.grid(axis="y", alpha=0.25, zorder=0); ax.tick_params(axis="x", labelsize=9, pad=6)
        print("  " + yl + ":", {k.replace("\n", " "): round(x, 4) for k, x in v.items()})
    fig.tight_layout(); save(a, fig, "calibration_performance_baselines_comparison", models)


def advantage_data(P, D, models):
    """One row per signal, train/test pair and model. y = Table 6 cross-domain ECE reduction minus the in-domain one."""
    bias = {(d, m, s): D[d, m][f"original_{s}_mu"].mean() - D[d, m]["accuracy"].mean() for d in C.DATASETS for m in models for s in C.SIGNALS}
    red = lambda tr, te, m, s, v: P[tr, te, m]["original_lc_" + v] - P[tr, te, m][f"calibrated_{s}_rewritten_lc_{v}"]
    R = []
    for s in C.SIGNALS:
        for tr, te in C.PAIRS:
            if tr == te: continue
            for m in models:
                e, f = C.METRICS["ece"], C.METRICS["fd"]
                R.append(dict(signal=s, train=tr, test=te, model=m.split("/")[1], bias_diff=abs(bias[tr, m, s] - bias[te, m, s]),
                              wasserstein=wasserstein_distance(D[tr, m][f"original_{s}_mu"], D[te, m][f"original_{s}_mu"]),
                              size_ratio=TOTAL[tr] / np.ceil(0.3 * {**TEST_ROWS, "truthful_qa": 572}[te] / 0.7),
                              ece_change_in_domain=red(te, te, m, s, e), ece_change_cross_domain=red(tr, te, m, s, e),
                              fd_change_in_domain=red(te, te, m, s, f), fd_change_cross_domain=red(tr, te, m, s, f)))
    d = pd.DataFrame(R); d["adv"] = d.ece_change_cross_domain - d.ece_change_in_domain
    for (s, tr, te), g in d.groupby(["signal", "train", "test"]):  # points must average to Table 6
        t6 = -C.change(P, models, tr, te, s, "ece")[0] + C.change(P, models, te, te, s, "ece")[0]
        assert abs(g.adv.mean() - t6) < 1e-9, (s, tr, te)
    return d, bias


def fmt_p(p): return "p<0.001" if p < 0.001 else f"p={p:.3f}"


def trend(ax, x, y, **kw):
    k, b = np.polyfit(x, y, 1); xs = np.linspace(x.min(), x.max(), 50); ax.plot(xs, k * xs + b, "k-", **kw)


def figs_advantage(a, P, D, models):
    d, _ = advantage_data(P, D, models)
    d.to_csv(os.path.join(a.out, C.name(a, "cross_domain_advantage", models) + ".csv"), index=False)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    for ax, s in zip(axes, C.SIGNALS):
        q = d[d.signal == s]
        for t in C.DATASETS:
            z = q[q.test == t]; ax.scatter(z.bias_diff, z.adv, label=f"Test={DS[t]}", color=DS_COL[t], s=50, alpha=0.7)
        trend(ax, q.bias_diff, q.adv, alpha=0.5, linewidth=1.5); ax.axhline(0, color="k", linewidth=0.5, linestyle="--")
        ax.set_xlabel("Bias difference |bias$_{train}$ - bias$_{test}$|"); ax.set_ylabel("Cross-domain advantage\n(ECE$_{in}$ - ECE$_{cross}$)")
        ax.set_title(SIG[s]); r, p = pearsonr(q.bias_diff, q.adv); print(f"  bias vs advantage {s}: r={r:.3f} {fmt_p(p)}")
        lo, hi = ax.get_ylim(); ax.set_ylim(lo - 0.18 * (hi - lo), hi); ax.text(0.05, 0.05, f"r={r:.2f}, {fmt_p(p)}", transform=ax.transAxes, fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center left", bbox_to_anchor=(0.85, 0.5), fontsize=10)
    fig.tight_layout(rect=[0, 0, 0.85, 1]); save(a, fig, "h2_bias_vs_advantage", models)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5)); fig.suptitle("Three Hypotheses for Cross-Domain Calibration Advantage", fontsize=14, fontweight="bold")
    d["log_ratio"] = np.log2(d.size_ratio)
    for ax, (c, title, xl) in zip(axes, [("log_ratio", "H1: Training Size", "log₂(training size ratio)\n(>0: cross-domain has more data)"),
                                         ("bias_diff", "H2: Shared Miscalibration Bias", "|Bias_train − Bias_test|\n(0 = identical miscalibration)"),
                                         ("wasserstein", "H3: Distribution Overlap", "Wasserstein distance between\nconfidence distributions")]):
        for s in C.SIGNALS:
            z = d[d.signal == s]; ax.scatter(z[c], z.adv, label=SHORT[s], color=SIG_COL[s], s=30, alpha=0.6)
        trend(ax, d[c], d.adv, linewidth=2); r, p = pearsonr(d[c], d.adv); print(f"  {title}: r={r:.3f} {fmt_p(p)}")
        ax.axhline(0, color="k", linewidth=0.5, linestyle="--"); ax.set_xlabel(xl); ax.set_ylabel("Cross-domain advantage (ECE)"); ax.set_title(f"{title}\n(r={r:.2f}, {fmt_p(p)})")
    axes[0].axvline(0, color="k", linewidth=0.5, linestyle="--", alpha=0.3); axes[0].legend(fontsize=7)
    fig.tight_layout(); save(a, fig, "summary_cross_domain_advantage", models)


def fig_miscalibration(a, D, models):
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.5))
    for ax, s in zip(axes, C.SIGNALS):
        for d in C.DATASETS:
            ax.scatter([D[d, m]["accuracy"].mean() for m in models], [D[d, m][f"original_{s}_mu"].mean() for m in models], label=DS[d], color=DS_COL[d], s=30, alpha=0.8)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.3, linewidth=1, label="Perfect calibration")
        ax.set_xlabel("Mean Accuracy"); ax.set_ylabel("Mean Confidence"); ax.set_title(SIG[s])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center left", bbox_to_anchor=(0.85, 0.5), fontsize=9)
    fig.tight_layout(rect=[0, 0, 0.85, 1]); save(a, fig, "h2_miscalibration_bias", models)


if __name__ == "__main__":
    a = C.args(__doc__); print(FIGURES, "\n")
    P, miss = C.load_perf(a.root); H, m2 = C.load_hedged(a.root); miss += m2
    f = {(d, m): f"{C.run_dir(a.root, d, d, m)}/calibration_details.csv" for d in C.DATASETS for m in C.MODELS if (d, d, m) in P}
    for k in [k for k, v in f.items() if not os.path.exists(v)]:
        miss.append(f"in-domain {k[0]}, {C.MODELS[k[1]]}: no calibration_details.csv"); del f[k]
    have = {(d, d, m) for d, m in f}
    ins = C.pick(a, "in-domain figures", have, IN)
    if ins:
        with ProcessPoolExecutor(6) as ex: D = dict(zip(f, ex.map(C.load_details, f.values())))
        for k, v in D.items():
            if v["blank_accuracy"]: print(f"  {k[0]} {C.MODELS[k[1]]}: {v['blank_accuracy']} not-attempted answers counted as incorrect")
        fig_change(a, P, ins); fig_reliability(a, P, D, ins); fig_miscalibration(a, D, ins)
        z = pd.read_pickle(C.FOLLOW + "/beta_rerun/rewrites_scores.pkl"); mu = np.nanmean(z["scores"].astype(float), axis=2); n = 0; B = {}
        for d, m, s, k in z["cells"]:
            assert len(D[d, m]["accuracy"]) == k; B[d, m, s] = mu[n:n + k]; n += k
        def beta_run(j):
            for (d, m, s), v in B.items(): D[d, m][f"calibrated_{s}_beta_guided_lc_mu"] = v[:, j]
        bins = lambda s: binned_spearman(*(np.concatenate([D[d, m][c] for d in C.DATASETS for m in ins]) for c in (f"calibrated_{s}_mu", f"calibrated_{s}_beta_guided_lc_mu")))
        five = []
        for j in range(5): beta_run(j); five.append([bins(s) for s in C.SIGNALS])
        print("  beta_guided rho per run (LC, TP, SU):", np.round(five, 4).tolist()); beta_run(0)  # the figure shows run 1
        rho = {k: fig_propagation(a, D, ins, k, f"signal{x}_linguistic_confidence_propagation") for k, x in (("rewritten", ""), ("beta_guided", "_beta"))}
        rho["beta_guided"] = float(np.mean(five)); fig_baselines(a, P, H, ins, rho)
    allp = C.pick(a, "cross-domain advantage figures", {k for k in P if k[0] != k[1]} | have, C.PAIRS)
    if allp: figs_advantage(a, P, D, allp)
    C.report_missing(miss)
