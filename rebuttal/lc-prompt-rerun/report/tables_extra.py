"""AUROC tables, five-run scoring stability and correctness change. LaTeX, same data as tables.py. Std across models uses n - 1, as in tab_signal_auroc.ipynb."""
import os, numpy as np, pandas as pd
import common as C
from concurrent.futures import ProcessPoolExecutor
DS = {"mmlu": "MMLU", "squadv2": "SQuAD~2.0", "truthful_qa": "TruthfulQA"}; SIG = {"lc": "Ling. Confidence", "tp": "Token Probability", "su": "Sem. Uncertainty"}
F = "/hdd/ivny/lc_prompt_v2/followup"


def pm(v, d=3): v = np.asarray(list(v), float); return f"{v.mean():.{d}f}$\\pm${v.std(ddof=1):.{d}f}"


def write(a, name, caption, label, cols, head, rows):
    body = "\n".join(r if r == "\\midrule" else r + " \\\\" for r in rows)
    t = f"\\begin{{table}}[t]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\resizebox{{\\linewidth}}{{!}}{{\n\\begin{{tabular}}{{{cols}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n}}\n\\end{{table}}\n"
    open(os.path.join(a.out, name), "w").write(t); print(t)


def block(rows, first): return ["\\midrule"] * (not first) + rows


if __name__ == "__main__":
    a = C.args(__doc__); P, m1 = C.load_perf(a.root); M = list(C.MODELS); assert not m1, m1
    k = [(d, m) for d in DS for m in M]
    with ProcessPoolExecutor(6) as ex: T = dict(zip(k, ex.map(C.load_details, [C.run_dir(a.root, d, d, m) + "/calibration_details.csv" for d, m in k])))
    H = {x: pd.read_csv(f"{a.root}/hedged_test/{x[0]}/{x[1]}.csv").iloc[0]["auroc"] for x in k}
    p = lambda d, c: [P[d, d, m][c + "_auroc_mean"] for m in M]; mr = lambda x: "\\multirow{3}{*}{" + x + "}"
    R1, R2, R3, R4 = [], [], [], []
    for i, d in enumerate(DS):
        acc = pm(T[d, m]["accuracy"].mean() for m in M)
        R1 += block([f"{mr(DS[d]) if j == 0 else ''} & {SIG[s]} & {mr(acc) if j == 0 else ''} & {pm(T[d, m][f'original_{s}_mu'].mean() for m in M)} & {pm(p(d, f'original_{s}'))}" for j, s in enumerate(SIG)], i == 0)
        R2 += block([f"{mr(DS[d]) if j == 0 else ''} & {SIG[s]} & {mr(pm(p(d, 'original_lc'))) if j == 0 else ''} & {pm(p(d, f'calibrated_{s}_rewritten_lc'))} & {mr(pm(H[d, m] for m in M)) if j == 0 else ''}" for j, s in enumerate(SIG)], i == 0)
    write(a, "table_signal_auroc.tex", "Model accuracy, mean confidence, and AUROC of each confidence signal mean on the held-out test questions, averaged across all five models (mean\\,$\\pm$\\,std across models).", "tab:signal-auroc", "llccc", "\\textbf{Dataset} & \\textbf{Signal} & Acc. & Mean Conf. & AUROC", R1)
    write(a, "table_ralc_auroc.tex", "Linguistic-space AUROC before and after in-domain RALC with the Hedged QA baseline, averaged across all five models (mean\\,$\\pm$\\,std across models). Higher is better.", "tab:ralc-auroc", "llccc", "\\textbf{Dataset} & \\textbf{Signal} & Original AUROC & Post-RALC AUROC & Hedged QA AUROC", R2)
    r = C.load_runs().groupby(["dataset", "method", "run"])[["gece", "fd", "ece", "auroc", "dauroc"]].mean(); assert len(r) == 3 * 11 * 5
    for i, d in enumerate(DS):
        g = lambda m, c: pm(r.loc[(d, m), c], 4) if not np.isnan(r.loc[(d, m), c]).any() else "--"
        q = [("Original", "--", "original"), ("Hedged QA", "--", "hedged_qa")] + [(n, SIG[s], f"{n.lower().replace('-', '_')}_{s}") for n in ("RALC", "Beta-Guided", "Scalar") for s in SIG]
        R3 += block([f"{'\\multirow{11}{*}{' + DS[d] + '}' if j == 0 else ''} & {n} & {s} & " + " & ".join(g(m, c) for c in ("ece", "auroc", "gece", "fd", "dauroc")) for j, (n, s, m) in enumerate(q)], i == 0)
    write(a, "table_scoring_stability.tex", "In-domain metrics over five independent runs (mean\\,$\\pm$\\,std of the five-model average over runs). For Beta-Guided, every run rewrites the answers again and scores the new rewrites; for the other methods, every run scores the same responses again, so their std does not include variation from rewriting. The scalar baseline has no distribution, so only standard ECE and AUROC apply.", "tab:scoring-stability", "lllccccc", "\\textbf{Dataset} & \\textbf{Method} & \\textbf{Signal} & Standard ECE & AUROC & Generalised ECE & Faithfulness Div. & dAUROC", R3)
    c = pd.read_csv(F + "/correctness_change.csv"); assert len(c) == 150; b = pd.read_csv(F + "/beta_correctness.csv"); assert len(b) == 225
    c = pd.concat([c[~c.method.str.startswith("beta")], b], ignore_index=True); c["g"] = c.method.str.replace(r"_(lc|tp|su)$", "", regex=True); W = dict(ralc="RALC", scalar="Scalar", beta_guided="Beta-Guided", hedged_qa_new_answers="Hedged QA")
    c = c.groupby(["dataset", "g", "model"]).mean(numeric_only=True) * 100
    for i, d in enumerate(DS):
        R4 += block([f"{'\\multirow{5}{*}{' + DS[d] + '}' if j == 0 else ''} & {W[g]} & " + " & ".join(f"{c.loc[(d, g, m), 'change']:.1f}" for m in M) + " & " + " & ".join(f"{c.loc[(d, g), v].mean():.1f}" for v in ("change", "correct_to_incorrect", "incorrect_to_correct")) for j, g in enumerate(W)]
                    + [" & \\textit{Grader noise} & " + " & ".join(f"{c.loc[(d, 'ralc', m), 'grader_self_change']:.1f}" for m in M) + f" & {c.loc[(d, 'ralc'), 'grader_self_change'].mean():.1f} & -- & --"], i == 0)
    write(a, "table_correctness_change.tex", "Percentage of in-domain test answers whose graded correctness changes between the original and the rewritten answer (averaged over the three signals; for Beta-Guided also over five independent rewriting runs). Hedged QA answers each question anew. Grader noise is the change when the same original answer is graded twice.", "tab:correctness-change", "llcccccccc", "\\textbf{Dataset} & \\textbf{Method} & " + " & ".join(C.MODELS[m] for m in M) + " & Mean & Correct$\\to$Incorrect & Incorrect$\\to$Correct", R4)
