"""Rebuild Table 2 (% change), Table 6 (absolute change), Table 8 (detailed in-domain) and the scalar-baseline table.

New results:  python tables.py
Test on old:  python tables.py --root /hdd/ivny --allow-partial --out out/old_data_test
"Before" is original_lc and "after" is calibrated_{lc,tp,su}_rewritten_lc, both read from the same run.
"""
import os
import numpy as np
import pandas as pd
import common as C

SIG = {"lc": r"Linguistic\\Confidence", "tp": r"Token\\Probability", "su": r"Semantic\\Uncertainty"}
DS = {"mmlu": "MMLU", "squadv2": "SQuAD~2.0", "truthful_qa": "TruthfulQA"}


def save(a, stem, models, tex):
    lab = C.label(a, models)
    if lab:
        tex = f"% {lab}\n" + tex.replace(r"\caption{", r"\caption{\textbf{[" + lab.replace("_", r"\_") + "]} ", 1)
    f = os.path.join(a.out, C.name(a, stem, models) + ".tex")
    open(f, "w").write(tex + "\n"); print("wrote", f)


def change_table(P, models, pct):
    def cell(tr, te, s, metric):
        v, e = C.change(P, models, tr, te, s, metric, pct)
        col = "green" if v < 0 else "red"
        body = rf"{abs(v)*100:.2f}$\pm${e*100:.2f}\%" if pct else rf"{abs(v):.4f}$\pm${e:.4f}"
        return rf"\textcolor{{{col}!70!black}}{{$\Delta${body}}}"
    kind, rep = ("percentage", "the percentage change") if pct else ("value", "the value change")
    L = [r"\begin{table}[t]", r"\centering",
         rf"\caption{{In-domain and cross-domain linguistic-space calibration metric {kind} changes for both Faithfulness Divergence and generalised ECE. We report {rep} relative to the pre-calibration metrics (mean\,$\pm$\,std across models). Green text indicates calibration improvement (lower error), red indicates deterioration.}}",
         r"\label{tab:cross-domain-calibration" + ("" if pct else "-value-chg") + "}", r"\resizebox{\linewidth}{!}{",
         r"\begin{tabular}{p{2cm}p{2cm}lccc}", r"\toprule",
         r"\textbf{Metric} & \textbf{Signal} & \textbf{Train/Test} & {MMLU} & SQuAD~2.0 & {TruthfulQA} \\", r"\midrule"]
    for i, (metric, title) in enumerate([("fd", r"Faithfulness\\Divergence"), ("ece", r"Generalised\\ECE")]):
        if i: L.append(r"\midrule")
        L.append(rf"\multirow{{9}}{{=}}{{\textbf{{{title}\\Mean\\Reduction}}}}")
        for j, s in enumerate(C.SIGNALS):
            if j: L.append(r"\cmidrule(lr){2-6}")
            L.append(rf"& \multirow{{3}}{{=}}{{{SIG[s]}}}")
            for k, tr in enumerate(C.DATASETS):
                L.append(("& " if k == 0 else "& & ") + f"{DS[tr]} & " + " & ".join(cell(tr, te, s, metric) for te in C.DATASETS) + r" \\")
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}", "}", r"\end{table}"])


def table8(P, H, models):
    """Five independent scoring runs of the same responses: mean and std (n - 1) per dataset, model and signal, plus the five-model average (std of that average over runs)."""
    F = "/hdd/ivny/lc_prompt_v2/followup/"; r = pd.read_csv(F + "rescore_runs.csv"); h = pd.read_csv(F + "hedged_runs.csv").assign(method="hedged")
    r = pd.concat([r, h])[["dataset", "model", "method", "run", "fd", "gece"]]; av = r.groupby(["dataset", "method", "run"])[["fd", "gece"]].mean().reset_index().assign(model="avg")
    r = pd.concat([r, av]).set_index(["dataset", "model", "method"]).sort_index()
    for d in C.DATASETS:  # run 0 must be the run used in every other table
        for m in models:
            for k, c in [("original", "original_lc")] + [(f"ralc_{s}", f"calibrated_{s}_rewritten_lc") for s in C.SIGNALS] + [("hedged", None)]:
                x = r.loc[(d, m, k)]; assert sorted(x.run) == [0, 1, 2, 3, 4], (d, m, k); x = x[x.run == 0].iloc[0]
                for v, w in (("fd", "fd"), ("gece", "ece")):
                    y = P[d, d, m][f"{c}_{C.METRICS[w]}"] if c else H[d, m][w]; assert abs(x[v] - y) < 5e-3, (d, m, k, v, x[v], y)
    def pm(d, m, k, v): x = r.loc[(d, m, k), v]; return rf"{x.mean():.3f}{{\scriptstyle\pm{x.std(ddof=1):.3f}}}"
    def ar(d, m, k, v): return rf"${pm(d, m, 'original', v)} \to {pm(d, m, k, v)}$"
    L = [r"\begin{table*}[ht]", r"\centering",
         r"\caption{Detailed in-domain calibration results compared with Hedged QA across datasets, models and signals. Lower is better for all metrics. Values are the mean\,$\pm$\,std over five independent scoring runs of the same responses; for the average rows, the std is that of the five-model average over runs.}",
         r"\label{tab:detailed-in-domain-calibration-vs-hedged-qa-baseline}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lllcccc}", r"\toprule",
         r"\multirow{3}{*}{Dataset}", r"  & \multirow{3}{*}{Model}", r"  & \multirow{3}{*}{Estimator}",
         r"  & \multicolumn{2}{c}{\textbf{In-Domain Calibration}}" + "\n" + r"  & \multicolumn{2}{c}{\textbf{Hedged QA}} \\", r"\cmidrule(lr){4-5} \cmidrule(lr){6-7}"]
    head = lambda t: rf"\makecell{{Faithfulness \\ Divergence \\ (Orig.\ $\to$ {t})}}" + "\n" + rf"       & \makecell{{Generalised \\ ECE \\ (Orig.\ $\to$ {t})}}"
    L += ["  & & & " + head("Calib.") + "\n       & " + head("Hedged") + r" \\", r"\midrule"]
    for i, d in enumerate(["mmlu", "truthful_qa", "squadv2"]):  # dataset and signal order of the original Table 8
        if i: L.append(r"\midrule")
        for j, m in enumerate(list(models) + ["avg"]):
            if j: L.append(r"\cmidrule(l){2-7}")
            for k, s in enumerate(["lc", "su", "tp"]):
                name = C.MODELS.get(m, r"\textbf{Average}")
                lead = (rf" \multirow{{{3*len(models)+3}}}{{*}}{{{DS[d]}}}" if j == k == 0 else "") + (rf" & \multirow{{3}}{{*}}{{{name}}}" if k == 0 else " &")
                c = [ar(d, m, f"ralc_{s}", v) for v in ("fd", "gece")] + (["", ""] if k else [rf"\multirow{{3}}{{*}}{{{ar(d, m, 'hedged', v)}}}" for v in ("fd", "gece")])
                L.append(f"{lead} & " + {"lc": "Linguistic Conf.", "su": "Semantic Unc.", "tp": "Token Prob."}[s] + " & " + " & ".join(c) + r" \\")
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}%", "}", r"\end{table*}"])


def scalar_table(S, models):
    def cell(d, k):
        x = np.array([S[d, m][k] for m in models]); return x.mean(), C.bootstrap(x, np.zeros_like(x), False)[1]
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Standard ECE (10 equal-width bins on mean confidence; lower is better) of the original responses, a scalar baseline (hedges retrieved by mean only, one scalar confidence per response), RALC and Direct Beta-Guided rewriting, in-domain, on the same test questions. Each model's value is its mean over five runs; $\pm$ is the bootstrap standard error of the five-model average. Bold marks the lowest value in each row.}",
         r"\label{tab:scalar-baseline}", r"\resizebox{\linewidth}{!}{", r"\begin{tabular}{llcccc}", r"\toprule",
         r"\textbf{Dataset} & \textbf{Signal} & Original & Scalar Baseline & Beta-Guided & RALC \\", r"\midrule"]
    for i, d in enumerate(C.DATASETS):
        if i: L.append(r"\midrule")
        for j, s in enumerate(C.SIGNALS):
            v = [cell(d, k) for k in ("original_lc", f"scalar_{s}_rewritten", f"beta_guided_{s}", f"ralc_{s}_rewritten")]
            lo = min(x for x, _ in v)
            c = [(rf"\textbf{{{x:.3f}}}" if x == lo else f"{x:.3f}") + rf"$\pm${e:.3f}" for x, e in v]
            if j: c[0] = ""
            else: c[0] = rf"\multirow{{3}}{{*}}{{{c[0]}}}"
            L.append((rf"\multirow{{3}}{{*}}{{{DS[d]}}}" if j == 0 else "") + " & " + SIG[s].replace(r"\\", " ") + " & " + " & ".join(c) + r" \\")
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}", "}", r"\end{table}"])


def check_starts(P):
    """The start is the error of the untouched answers, so it cannot depend on the training set."""
    for te in C.DATASETS:
        for m in C.MODELS:
            for k, v in C.METRICS.items():
                x = {tr: P[tr, te, m][f"original_lc_{v}"] for tr in C.DATASETS if (tr, te, m) in P}
                if x and max(x.values()) - min(x.values()) > (.005 if k == "ece" else .05):
                    print(f"WARNING: {k} start for {te}, {C.MODELS[m]} depends on the training set:", {a: round(b, 4) for a, b in x.items()})


if __name__ == "__main__":
    a = C.args(__doc__)
    P, m1 = C.load_perf(a.root); H, m2 = C.load_hedged(a.root); S, m3 = C.load_scalar(a.root)
    check_starts(P)
    ms = C.pick(a, "Tables 2 and 6", P, C.PAIRS)
    if ms:
        save(a, "table2_pct", ms, change_table(P, ms, True)); save(a, "table6_value", ms, change_table(P, ms, False))
        rows = []
        for tr, te in C.PAIRS:
            for s in C.SIGNALS:
                for k, v in C.METRICS.items():
                    b, z = (np.array([P[tr, te, m][f"{c}_{v}"] for m in ms]) for c in ("original_lc", f"calibrated_{s}_rewritten_lc"))
                    r = dict(train=tr, test=te, signal=s, metric=k, before=b.mean(), after=z.mean())
                    r.update({f"{C.MODELS[m]} {n}": q for m, x, y in zip(ms, b, z) for n, q in (("before", x), ("after", y))}); rows.append(r)
        f = os.path.join(a.out, C.name(a, "tables_2_6_values", ms) + ".csv"); pd.DataFrame(rows).to_csv(f, index=False); print("wrote", f)
    ms = C.pick(a, "Table 8", P, [(d, d) for d in C.DATASETS])
    if ms: save(a, "table8_detailed", ms, table8(P, H, ms))
    for (d, m), s in C.load_scalar(a.root, True)[0].items():  # single run, same rows: these three must equal the calibration run's own standard ECE
        if (d, d, m) in P:
            for x, y in [("original_lc", "original_lc")] + [(q.format(t), w.format(t)) for t in C.SIGNALS for q, w in (("ralc_{}_rewritten", "calibrated_{}_rewritten_lc"), ("beta_guided_{}", "calibrated_{}_beta_guided_lc"))]:
                if abs(s[x] - P[d, d, m][y + "_ece_mean"]) > 1e-6:
                    raise SystemExit(f"scalar baseline {d} {m}: {x} differs from {y}_ece_mean; it was not computed on the same rows/results")
    ms = C.pick(a, "Scalar-baseline table", S, [(d,) for d in C.DATASETS])
    if ms: save(a, "table_scalar_baseline", ms, scalar_table(S, ms))
    C.report_missing(m1 + m2 + m3)
