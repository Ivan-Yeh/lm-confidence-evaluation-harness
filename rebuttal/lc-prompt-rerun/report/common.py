"""Shared loading for tables.py and charts.py. Reads files only; needs no GPU and no repo import."""
import argparse, glob, os, re, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_ROOT = "/hdd/ivny/lc_prompt_v2/appendix"  # metrics recomputed with the paper's appendix rules (recompute_appendix.py)
# Order matters: the bootstrap (seed 42) draws model indices in this order.
MODELS = {"mistralai/Mistral-7B-Instruct-v0.3": "Mistral-7B-Inst.", "google/gemma-4-31B-it": "Gemma-4-31B-It.",
          "meta-llama/Llama-3.1-8B-Instruct": "Llama-3.1-8B-Inst.", "openai/gpt-oss-20b": "GPT-OSS-20B",
          "qwen/Qwen3-8B": "Qwen3-8B-Inst."}
DATASETS = ["mmlu", "squadv2", "truthful_qa"]
SIGNALS = ["lc", "tp", "su"]
PAIRS = [(a, b) for a in DATASETS for b in DATASETS]
METRICS = {"fd": "faithfulness_divergence", "ece": "generalised_ECE"}
SCALAR_ROWS = ["original_lc"] + [k.format(s) for s in SIGNALS for k in ("scalar_{}_rewritten", "ralc_{}_rewritten", "beta_guided_{}")]


def args(doc):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=NEW_ROOT)
    p.add_argument("--out", default=os.path.join(HERE, "out"))
    p.add_argument("--allow-partial", action="store_true",
                   help="use only the models complete for the whole table/figure; output is labelled and named PARTIAL")
    p.add_argument("--entailment-csv", help="charts.py only: columns name,score with rows hedged_qa, beta_guided, ralc")
    a = p.parse_args()
    if "paper_materials" in os.path.abspath(a.out).split(os.sep):
        sys.exit("refusing to write into paper_materials")
    os.makedirs(a.out, exist_ok=True)
    a.old = os.path.realpath(a.root) != os.path.realpath(NEW_ROOT)
    return a


def label(a, models):
    """Text that must appear on the output, or '' for a complete new-data result."""
    t = [f"OLD DATA, TEST ONLY (root {a.root})"] if a.old else []
    if len(models) < len(MODELS):
        t.append(f"PARTIAL: {len(models)} of {len(MODELS)} models ({', '.join(MODELS[m] for m in models)})")
    return "; ".join(t)


def name(a, stem, models):
    return stem + ("_OLD_DATA" if a.old else "") + ("_PARTIAL" if len(models) < len(MODELS) else "")


def run_dir(root, train, test, model):
    if train == test:
        return f"{root}/direct_qa_in_domain_calibration/{test}/{model}"
    return f"{root}/direct_qa_cross_domain_calibration/{train}--{test}/{model}"


def needed(train, test):
    x = ["original_lc"] + [f"calibrated_{s}_rewritten_lc" for s in SIGNALS]
    if train == test:
        x += [f"calibrated_{s}_beta_guided_lc" for s in SIGNALS]
    return [f"{p}_{m}" for p in x for m in METRICS.values()]


def load_perf(root):
    """{(train, test, model): Series}, [missing cells]. A cell with an absent or non-finite metric counts as missing."""
    P, miss = {}, []
    for a, b in PAIRS:
        for m in MODELS:
            f = run_dir(root, a, b, m) + "/calibration_performance.csv"
            where = f"{'in-domain ' + b if a == b else a + ' -> ' + b}, {MODELS[m]}"
            if not os.path.exists(f):
                miss.append(f"{where}: no calibration_performance.csv"); continue
            s = pd.to_numeric(pd.read_csv(f, index_col="metric")["value"], errors="coerce")
            bad = [k for k in needed(a, b) if not np.isfinite(s.get(k, np.nan))]
            if bad:
                miss.append(f"{where}: no value for {', '.join(bad)}"); continue
            P[a, b, m] = s
    if os.environ.get("EXACT_FD") == "1":  # fd_stable.py: FD without the rounding error of the repo's formula
        e = pd.read_csv(f"{root}/fd_stable.csv").set_index(["train", "test", "model", "col"])["stable"]
        for (a, b, m), s in P.items():
            for c in [x[: -len(METRICS["fd"]) - 1] for x in needed(a, b) if x.endswith(METRICS["fd"])]:
                assert abs(s[f"{c}_{METRICS['fd']}"] - e[a, b, m, c]) < 0.6, (a, b, m, c)
                s[f"{c}_{METRICS['fd']}"] = e[a, b, m, c]
    # "Before" does not depend on the training dataset: use the in-domain value for every pair with the same test dataset
    # (the saved ones differ by up to 0.001 gECE: one more test question, and gECE is estimated by random draws).
    for (a, b, m), s in P.items():
        if a != b and (b, b, m) in P:
            for k in METRICS.values():
                o, w = s[f"original_lc_{k}"], P[b, b, m][f"original_lc_{k}"]
                assert abs(o - w) <= 0.05 * max(w, 0.05), (a, b, m, k, o, w)
                s[f"original_lc_{k}"] = w
    return P, miss


def load_scalar(root, one_run=False):
    S, miss = {}, []
    for d in DATASETS:
        for m in MODELS:
            f = f"{root}/scalar_baseline/{d}/{m}/standard_ece.csv"
            if not os.path.exists(f):
                miss.append(f"scalar baseline {d}, {MODELS[m]}: no standard_ece.csv"); continue
            s = pd.to_numeric(pd.read_csv(f, index_col="metric")["standard_ece"], errors="coerce")
            bad = [k for k in SCALAR_ROWS if not np.isfinite(s.get(k, np.nan))]
            if bad:
                miss.append(f"scalar baseline {d}, {MODELS[m]}: no value for {', '.join(bad)}"); continue
            S[d, m] = s
    if not one_run and os.path.realpath(root) == os.path.realpath(NEW_ROOT):  # averages over the five runs
        q = run_means()["ece"]
        for (d, m), s in S.items():
            for k in SCALAR_ROWS:
                v = q[d, m, "original" if k == "original_lc" else k.replace("_rewritten", "")]
                assert k.startswith("beta") or abs(s[k] - v) < 0.03, (d, m, k, s[k], v); s[k] = v
    return S, miss


def load_hedged(root):
    """Hedged QA on the same test questions as RALC (figure_inputs.py hedged)."""
    H, miss = {}, []
    for d in DATASETS:
        for m in MODELS:
            f = f"{root}/hedged_test/{d}/{m}.csv"
            if os.path.exists(f):
                r = pd.read_csv(f).iloc[0]
                H[d, m] = {"fd": float(r["faithfulness_divergence"]), "ece": float(r["generalised_ece"])}
                if os.environ.get("EXACT_FD") == "1":
                    H[d, m]["fd"] = float(pd.read_csv(f"{root}/fd_stable_hedged.csv").set_index(["d", "m"]).loc[(d, m), "fd"])
            else:
                miss.append(f"Hedged QA {d}, {MODELS[m]}: not computed")
    return H, miss


FOLLOW = "/hdd/ivny/lc_prompt_v2/followup"


def load_runs():
    """In-domain metrics of all five runs of every method: original, hedged_qa, {ralc,scalar,beta_guided}_{lc,tp,su}.
    Original, RALC, scalar, Hedged QA: runs 0-4 re-score the same text. Beta-Guided: runs 1-5 each rewrite and score (beta_rerun.py)."""
    r = pd.concat([pd.read_csv(f"{FOLLOW}/rescore_runs.csv"), pd.read_csv(f"{FOLLOW}/hedged_runs.csv").assign(method="hedged_qa"),
                   pd.read_csv(f"{FOLLOW}/beta_runs.csv")], ignore_index=True)
    n = r.groupby(["dataset", "model", "method"]).run.nunique(); assert len(n) == 15 * 11 and (n == 5).all() and len(r) == 15 * 11 * 5
    return r


def run_means():
    return load_runs().groupby(["dataset", "model", "method"])[["fd", "gece", "ece"]].mean()


def pick(a, what, have, keys):
    """Models present for every key. All five, or None unless --allow-partial."""
    ok = [m for m in MODELS if all((*k, m) in have for k in keys)]
    if len(ok) == len(MODELS):
        return ok
    lost = ", ".join(MODELS[m] for m in MODELS if m not in ok)
    if not a.allow_partial or not ok:
        print(f"NOT WRITTEN: {what}. Incomplete models: {lost}."); return None
    print(f"PARTIAL: {what} without {lost}."); return ok


def report_missing(miss):
    print(f"\nMissing cells: {len(miss)}")
    for x in miss:
        print("  -", x)


def bootstrap(after, before, pct):
    """Change of the model means and its bootstrap SE over models (as in tab_cross_domain_post_hoc.ipynb)."""
    after, before = np.asarray(after, float), np.asarray(before, float)
    n, rng = len(after), np.random.default_rng(42)
    f = lambda x, y: (x.mean() - y.mean()) / y.mean() if pct else x.mean() - y.mean()
    boots = []
    for _ in range(1000):
        i = rng.integers(0, n, size=n)
        boots.append(f(after[i], before[i]))
    return f(after, before), float(np.std(boots))


def change(P, models, train, test, sig, metric, pct=False):
    g = lambda c: [P[train, test, m][f"{c}_{METRICS[metric]}"] for m in models]
    return bootstrap(g(f"calibrated_{sig}_rewritten_lc"), g("original_lc"), pct)


NUM = r"([0-9.]+(?:[eE][+-]?\d+)?)"


def load_details(f):
    """accuracy plus <column>_{mu,alpha,beta} from calibration_details.csv. Empty accuracy = not attempted = 0."""
    d = pd.read_csv(f, usecols=lambda c: c == "accuracy" or re.fullmatch(
        r"original_(lc|tp|su)|calibrated_(lc|tp|su)(_rewritten_lc|_beta_guided_lc)?", c), low_memory=False)
    out = {"accuracy": pd.to_numeric(d["accuracy"], errors="coerce").fillna(0.0).to_numpy()}
    out["blank_accuracy"] = int(d["accuracy"].isna().sum())
    for c in d.columns.drop("accuracy"):
        for k in ("mu", "alpha", "beta"):
            out[f"{c}_{k}"] = d[c].astype(str).str.extract(rf"\b{k}={NUM}")[0].astype(float).to_numpy()
    return out
