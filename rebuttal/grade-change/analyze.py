"""Answer change rate: how often does the grade differ between the original response and its RALC rewrite?
Correct = grade 1; everything else (incorrect, NOT_ATTEMPTED, unreadable) = not correct, as in the saved runs.
Control: saved grade vs new grade of the SAME original text = the grader disagreeing with itself.
Usage (repo root): python rebuttal/grade-change/analyze.py truthful_qa mmlu squadv2"""
import glob, json, os, sys
sys.path.insert(0, os.getcwd())
import pandas as pd
OUT = os.path.dirname(os.path.abspath(__file__)); ROOT = "/hdd/ivny/direct_qa_in_domain_calibration"
R = []
for ds in sys.argv[1:]:
    g = {(r["row"], r["text"]): r["grade"] for r in map(json.loads, open(f"{OUT}/grades_{ds}.jsonl"))}
    for f in sorted(glob.glob(f"{ROOT}/{ds}/*/*/calibration_details.pkl")):
        d = pd.read_pickle(f); m = f.split("/")[-2]
        look = lambda c: [g[(i, t if isinstance(t, str) else "")] for i, t in enumerate(d[c])]
        o = look("original_response"); saved = [1 if a == 1 else 0 for a in d.accuracy]
        for s in ("lc", "tp", "su"):
            R += [dict(dataset=ds, model=m, signal=s, row=i, saved=sv, orig=a, rew=b) for i, (sv, a, b) in enumerate(zip(saved, o, look(f"calibrated_{s}_rewritten_response")))]
r = pd.DataFrame(R); O, W = r.orig.eq(1), r.rew.eq(1)
r["change"] = O != W; r["c2i"] = O & ~W; r["i2c"] = ~O & W
r["to_na"] = r.orig.ne("NA") & r.rew.eq("NA"); r["unread"] = r.rew.isna()
r["acc_orig"], r["acc_rew"], r["grader_self"] = O, W, O != r.saved.eq(1); r["change_vs_saved"] = r.saved.eq(1) != W
r["changed_reliable"] = r.change.where(O == r.saved.eq(1))   # only originals graded the same both times
num = ["change", "c2i", "i2c", "acc_orig", "acc_rew", "grader_self", "change_vs_saved", "changed_reliable", "to_na", "unread"]
r["changed_reliable"] = r.changed_reliable.astype(float)
c = r.groupby(["dataset", "model", "signal"])[num].mean(); c.insert(0, "n", r.groupby(["dataset", "model", "signal"]).size()); c.to_csv(f"{OUT}/change_per_cell.csv")
pd.set_option("display.width", 220, "display.max_columns", 30)
P = lambda t: print((t * 100).round(1).to_string(), "\n")
b = c.reset_index(); P(b.groupby(["dataset", "model"])[num].mean())
for k in ("dataset", "model", "signal"): P(b.groupby(k)[num].mean())
print("ALL cells equal weight"); P(b[num].mean().to_frame().T); print("rewrites", len(r))
r[r.change][["dataset", "model", "signal", "row", "saved", "orig", "rew"]].to_csv(f"{OUT}/changed_rows.csv", index=False)
