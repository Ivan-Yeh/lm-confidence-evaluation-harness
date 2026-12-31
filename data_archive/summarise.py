#!/usr/bin/env python3
"""Small, readable CSVs of every reported number -> data_archive/summary/. Needs pandas and the unpacked results (default /hdd/ivny)."""
import os, sys, pandas as pd
R = (sys.argv[1] if len(sys.argv) > 1 else "/hdd/ivny") + "/lc_prompt_v2"; O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "summary"); os.makedirs(O, exist_ok=True)
DS = ["mmlu", "squadv2", "truthful_qa"]; MS = ["google/gemma-4-31B-it", "meta-llama/Llama-3.1-8B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3", "openai/gpt-oss-20b", "qwen/Qwen3-8B"]
read = lambda f: pd.read_csv(f"{R}/{f}")


def save(x, name, n):
    assert len(x) == n, (name, len(x)); x.round(6).to_csv(f"{O}/{name}", index=False); print(name, x.shape)


runs = pd.concat([read("followup/rescore_runs.csv"), read("followup/hedged_runs.csv").assign(method="hedged_qa"), read("followup/beta_runs.csv")])
save(runs.sort_values(["dataset", "method", "model", "run"])[["dataset", "method", "model", "run", "gece", "fd", "ece", "auroc", "dauroc"]], "in_domain_all_methods_five_runs.csv", 825)
K = {"gece": "generalised_ECE", "fd": "faithfulness_divergence", "ece": "ece_mean", "auroc": "auroc_mean", "dauroc": "dAUROC"}; L = []
for a in DS:
    for b in DS:
        for m in MS:
            f = f"direct_qa_in_domain_calibration/{b}" if a == b else f"direct_qa_cross_domain_calibration/{a}--{b}"
            p = read(f"appendix/{f}/{m}/calibration_performance.csv").set_index("metric").value; q = read(f"appendix/direct_qa_in_domain_calibration/{b}/{m}/calibration_performance.csv").set_index("metric").value
            for s in ("lc", "tp", "su"): L.append(dict(train=a, test=b, model=m, signal=s, **{f"{k}_{w}": z[f"{c}_{v}"] for k, v in K.items() for w, z, c in (("before", q, "original_lc"), ("after", p, f"calibrated_{s}_rewritten_lc"))}))
save(pd.DataFrame(L), "ralc_in_and_cross_domain_run0.csv", 135)
c = read("followup/correctness_change.csv"); c = pd.concat([c[~c.method.str.startswith("beta")].assign(run=0), read("followup/beta_correctness.csv")])
save(c.sort_values(["dataset", "method", "model", "run"]), "correctness_change.csv", 330)
e = read("entailment_cells.csv"); e = pd.concat([e[~e.method.str.startswith("beta")].assign(run=0), read("followup/beta_entailment.csv")])
save(e.sort_values(["dataset", "method", "model", "run"])[["dataset", "method", "model", "run", "n", "score"]], "entailment.csv", 285)
