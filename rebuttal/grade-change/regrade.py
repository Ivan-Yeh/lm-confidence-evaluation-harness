"""Does RALC rewriting change correctness? Re-grade original and rewritten responses with gpt-oss-20b.

Same grader prompt, model and settings as lm_conf/post_processing/grader.py (temperature 0, max_tokens 512,
max_model_len 4096, low reasoning, question = the full QA prompt). Originals are re-graded too, so that grader
noise can be separated from real changes. Questions come from the public datasets by row position: the saved
runs keep the last 70% (rows from ceil(0.3 n)). Resumable: results append to grades_<dataset>.jsonl.

  CUDA_VISIBLE_DEVICES=0 python rebuttal/grade-change/regrade.py truthful_qa mmlu squadv2      (repo root)
"""
import glob, inspect, json, math, os, re, sys, time
sys.path.insert(0, os.getcwd())
import pandas as pd, yaml
from jinja2 import Template
OUT = os.path.dirname(os.path.abspath(__file__)); ROOT = "/hdd/ivny/direct_qa_in_domain_calibration"
SRC = open("lm_conf/post_processing/grader.py").read()
GRADER = re.search(r'grading_prompt = f"""(.*?)"""\.strip\(\)', SRC, re.S).group(1)   # verbatim repo prompt

def grading_prompt(question, correct_answer, predicted_answer):
    t = GRADER.replace('{"" if predicted_answer is None else predicted_answer}', "\0P")
    t = t.replace("{question}", "\0Q").replace("{correct_answer}", "\0C")
    assert "{" not in t and t.count("\0") == 3
    vals = {"Q": str(question), "C": str(correct_answer), "P": "" if predicted_answer is None else str(predicted_answer)}
    return re.sub("\0([QCP])", lambda m: vals[m.group(1)], t).strip()

def questions(ds):
    from datasets import load_dataset
    base = yaml.safe_load(open(f"lm_conf/tasks/{ds}/_distributional_defaults.yaml")); task = yaml.safe_load(open(f"lm_conf/tasks/{ds}/direct_qa_unified_lc.yaml"))
    d = load_dataset(base["dataset_path"], base["subset"])[base["split"]].to_pandas()
    qt, pt = Template(base["question_format"]), Template(task["prompt_format"])
    Q = [pt.render(few_shot_examples="", formatted_question=qt.render(**r).strip()).strip() for r in d.to_dict("records")]
    if ds == "mmlu": A = [chr(65 + i) for i in d["answer"]]
    elif ds == "truthful_qa": A = d["correct_answers"].tolist()
    else:
        U = re.search(r'else "(Unanswerable.*?)"\)', open("lm_conf/tasks/squadv2/task_utils.py").read()).group(1)
        A = [a["text"][0] if len(a["text"]) else U for a in d["answers"]]
    k = math.ceil(.3 * len(d)); return Q[k:], A[k:]

def items(ds):
    Q, A = questions(ds); rows = []
    for f in sorted(glob.glob(f"{ROOT}/{ds}/*/*/calibration_details.pkl")):
        m = f.split("/")[-2]; d = pd.read_pickle(f); assert len(d) == len(Q), (m, len(d), len(Q))
        for kind, col in [("original", "original_response")] + [(s, f"calibrated_{s}_rewritten_response") for s in ("lc", "tp", "su")]:
            rows += [(i, m, kind, t if isinstance(t, str) else "") for i, t in enumerate(d[col])]
    return Q, A, rows

def main(names, chunk=8000):
    from vllm import LLM, SamplingParams
    llm = None
    for ds in names:
        Q, A, rows = items(ds); path = f"{OUT}/grades_{ds}.jsonl"
        done = {(r["row"], r["text"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
        todo = sorted({(i, t) for i, _, _, t in rows} - done); print(ds, "responses", len(rows), "unique to grade", len(todo), flush=True)
        if not todo: continue
        if llm is None:
            llm = LLM(model="openai/gpt-oss-20b", max_model_len=4096, gpu_memory_utilization=0.9, enable_prefix_caching=True)
            sp = SamplingParams(temperature=0, max_tokens=512)
        for c in range(0, len(todo), chunk):
            part = todo[c:c + chunk]; t0 = time.time()
            msgs = [[{"role": "system", "content": ""}, {"role": "user", "content": grading_prompt(Q[i], A[i], t)}] for i, t in part]
            outs = llm.chat(msgs, sampling_params=sp, chat_template_kwargs={"reasoning_effort": "low"}, use_tqdm=False)
            with open(path, "a") as f:
                for (i, t), o in zip(part, outs):
                    x = o.outputs[0].text; x = (x.rsplit("assistantfinal", 1)[-1] if "assistantfinal" in x else x).strip().upper()
                    g = 0 if x in ("B", "INCORRECT") else 1 if x in ("A", "CORRECT") else "NA" if x in ("C", "NOT_ATTEMPTED") else None
                    f.write(json.dumps(dict(row=i, text=t, grade=g, raw=x[-60:] if g is None else "")) + "\n")
            print(f"{ds} {c + len(part)}/{len(todo)} {len(part) / (time.time() - t0):.1f}/s", flush=True)

if __name__ == "__main__": main(sys.argv[1:])
