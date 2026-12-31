"""Rebuild the detailed in-domain table (FD, generalised ECE) with the RALC rewrites' OWN correctness grades.
Only the "Calib." numbers of the 4 models with regraded rewrites change; Orig., Hedged QA and Gemma are kept.
gECE is computed exactly from the Beta CDF (the repo samples 1000 draws per row; same quantity, no sampling noise).
Usage (repo root): python rebuttal/grade-change/rebuild_table.py   (needs table_original.tex next to it)"""
import json, os, re, sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
from scipy.special import betainc, betaln, psi
OUT = os.path.dirname(os.path.abspath(__file__)); ROOT = "/hdd/ivny/direct_qa_in_domain_calibration"
DS = {"MMLU": "mmlu", "TruthfulQA": "truthful_qa", "SQuAD~2.0": "squadv2"}
MD = {"Mistral-7B-Inst.": "mistralai/Mistral-7B-Instruct-v0.3", "Llama-3.1-8B-Inst.": "meta-llama/Llama-3.1-8B-Instruct",
      "GPT-OSS-20B": "openai/gpt-oss-20b", "Qwen3-8B": "qwen/Qwen3-8B", "Gemma-4-31B-IT": None}
SG = {"Linguistic Conf.": "lc", "Token Prob.": "tp", "Semantic Unc.": "su"}
def gece(a, b, y):
    e = np.linspace(0, 1, 11); F = np.diff(betainc(a[:, None], b[:, None], e), axis=1)
    G = np.diff(betainc(a[:, None] + 1, b[:, None], e), axis=1) * (a / (a + b))[:, None]
    return np.abs((F * y[:, None]).sum(0) - G.sum(0)).sum() / len(y)
def fd(a, b, y):
    p, q = a + y, b + 1 - y
    kl = betaln(a, b) - betaln(p, q) + (p - a) * psi(p) + (q - b) * psi(q) - (p + q - a - b) * psi(p + q)  # same operation order as the repo
    return np.maximum(0, (a + b + 1e-8) * kl).mean()
def cell(k):
    ds, m = k; d = pd.read_pickle(f"{ROOT}/{ds}/{m}/calibration_details.pkl")
    g = {(r["row"], r["text"]): r["grade"] for r in map(json.loads, open(f"{OUT}/grades_{ds}.jsonl"))}
    new = lambda c: np.array([g[(i, t if isinstance(t, str) else "")] == 1 for i, t in enumerate(d[c])], float)
    saved = np.array([x == 1 for x in d.accuracy], float); no = new("original_response"); R = []
    def ab(c):
        ok = np.array([x is not None and hasattr(x, "alpha_param") and x.is_valid() for x in d[c]])
        return ok, np.array([x.alpha_param for x in d[c][ok]], float), np.array([x.beta_param for x in d[c][ok]], float)
    for s in ("lc", "tp", "su"):
        ok, a, b = ab(f"calibrated_{s}_rewritten_lc"); ko, ao, bo = ab("original_lc"); nw = new(f"calibrated_{s}_rewritten_response")
        r = dict(dataset=ds, model=m, signal=s, n=len(d), bad=int((~ok).sum() + (~ko).sum()))
        for nm, f in (("fd", fd), ("gece", gece)):
            r |= {f"{nm}_orig_saved": f(ao, bo, saved[ko]), f"{nm}_orig_new": f(ao, bo, no[ko]),
                  f"{nm}_calib_saved": f(a, b, saved[ok]), f"{nm}_calib_new": f(a, b, nw[ok])}
        R.append(r)
    return R
if __name__ == "__main__":
    keys = [(d, m) for d in DS.values() for m in MD.values() if m]
    with ProcessPoolExecutor(6) as p: r = pd.DataFrame(sum(p.map(cell, keys), []))
    r.to_csv(f"{OUT}/table_cells.csv", index=False); T = r.set_index(["dataset", "model", "signal"])
    ds = md = None; out = []; cmp = []
    for l in open(f"{OUT}/table_original.tex"):
        for k in DS:
            if re.search(r"\\multirow\{15\}\{\*\}\{" + re.escape(k) + r"\}", l): ds = DS[k]
        for k in MD:
            if "{" + k + "}" in l: md = k
        s = next((v for k, v in SG.items() if f"& {k} &" in l), None)
        if s:
            v = re.findall(r"\$([\d.]+) \\to ([\d.]+)\$", l)[:2]
            rec = dict(dataset=ds, model=md, signal=s, t_fd_o=v[0][0], t_fd_c=v[0][1], t_ge_o=v[1][0], t_ge_c=v[1][1])
            if MD[md]:
                t = T.loc[(ds, MD[md], s)]; it = iter([t.fd_calib_new, t.gece_calib_new])
                l = re.sub(r"\$([\d.]+) \\to ([\d.]+)\$", lambda m: f"${m[1]} \\to {next(it):.3f}$", l, count=2)
                rec |= t.to_dict()
            cmp.append(rec)
        out.append(l)
    assert len(cmp) == 45
    open(f"{OUT}/table_regraded.tex", "w").writelines(out)
    c = pd.DataFrame(cmp); num = [x for x in c if x.startswith("t_")]; c[num] = c[num].astype(float); c.to_csv(f"{OUT}/table_comparison.csv", index=False)
