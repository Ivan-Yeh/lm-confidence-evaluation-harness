# Project map for agents

Code, results and paper material for **"Retrieval-Augmented Linguistic Calibration" (RALC)**, https://arxiv.org/abs/2605.19344. Branch: `paper`.
RALC rewrites a model's answer so that its wording ("probably", "I'm certain") matches a calibrated confidence.

**All results were redone on 2026-12-30. Numbers in the published PDF, and in most notebooks' saved output, are superseded.**

## Where to look

| I want to... | Go to |
|---|---|
| See the current numbers | `paper_materials/tables/*.tex`; per model and run: `data_archive/summary/*.csv` |
| See the current figures | `paper_materials/figs/` |
| Know how a number was made, or what a file or column means | `docs/results-guide.md` |
| Get the raw answers, rewrites and judge scores | `data_archive/README.md` (unpack script and ready-made agent prompt) |
| Rebuild tables or figures | `rebuttal/lc-prompt-rerun/report/`, commands in `docs/results-guide.md` |
| Change the method | `calibration/`, prompts in `calibration/utils.py` and `calibration/in_domain_calibration.py` |
| Change the judge prompt or Beta fit | `build_linguistic_judge_prompt`, `fit_beta` in `lm_conf/confidence_metrics/distributionals.py` |
| Change gECE, FD or AUROC | `lm_conf/post_processing/metrics.py` |
| Understand an old number or a rebuttal experiment | `docs/legacy-notes.md` |

## Folders

| Folder | Contents | Status |
|---|---|---|
| `lm_conf/` | Step 1: ask questions, cluster answers, grade, estimate confidence. Hydra tasks in `tasks/<dataset>/` | active |
| `calibration/` | Step 2: calibrate, retrieve hedges, rewrite, score again (`in_domain_...`, `cross_domain_...`) | active |
| `linguistic_confidence_lexicon/` | Hedging phrases with confidence scores, and the retrieval code | active |
| `rebuttal/lc-prompt-rerun/` | The 2026-12-30 rerun: baselines, five-run repeats, tables, figures | active |
| `paper_materials/` | `tables/`, `figs/` (current); `fig_*`, `tab_*` notebooks (originals, many read deleted data) | output |
| `data_archive/` | All results, packed for GitHub | data |
| `docs/` | Guides | docs |
| other `rebuttal/*` | Finished side experiments | history |
| `llm_evaluator_test/`, `prototypes/`, `scripts/` | Judge validation, early experiments, old run scripts (read before running) | history |

## Pipeline

| Stage | Code |
|---|---|
| Sample 20 answers, cluster them, take the first of the largest cluster | `lm_conf/__main__.py`, `_build_semantic_majority_clusters` in `distributionals.py` |
| Confidence signals: `lc` (linguistic), `tp` (token probability), `su` (semantic uncertainty) | `distributional_*` in `distributionals.py` |
| Grade correctness (gpt-oss-20b) | `llm_grader` in `lm_conf/post_processing/grader.py` |
| Calibrate the mean (Platt), keep the concentration kappa | `..._numerical_post_hoc_calibration` in `calibration/utils.py` |
| Retrieve hedges: 30 nearest means, then Wasserstein-1, top 5 | `linguistic_confidence_lexicon/linguistic_calibrator.py` |
| Rewrite (gpt-oss-20b), then score with 3 judges x 3 | `calibration/{in,cross}_domain_calibration.py` |

Datasets: `mmlu`, `squadv2`, `truthful_qa`. Models: Mistral-7B, Gemma-4-31B, Llama-3.1-8B, gpt-oss-20b, Qwen3-8B.
Questions are shuffled (seed 42); the first 30% fit the calibration map and the other 70% are the test set for every method.

## Running

Python: `~/miniconda3/envs/llm/bin/python`. Run from the repo root; some paths are relative.

```
python -m lm_conf dataset=truthful_qa task=direct_qa_unified_lc limit=null rounds=1 qa_model.name=<hf id>
# then _tp and _su with cache_path=<that lc run dir>, so all signals share the same samples and grades
python -m calibration.in_domain_calibration --dataset truthful_qa --model <hf id> --breakpoint metrics
python -m calibration.cross_domain_calibration --train mmlu --test truthful_qa --model <hf id> --breakpoint metrics
```

- Task defaults use `limit: 200`; pass `limit=null` for all questions.
- API backends (`together_ai*`) exit after generation. Run again with `qa_model.backend=vllm` and `cache_path=`.
- Output goes to `/hdd/ivny/...` if `/hdd` exists, else `ivny/...`. Calibration picks the *latest* run directory.

## Traps

- **The judge prompt in the code is newer than the results** (it adds SDs to the scale; results were not rescored). To add runs to the existing results, use the old prompt: see "Judge prompt" in `docs/results-guide.md`.
- **Calibration caches are checked by row count only.** After changing the method, prompt, `--top_k` or lexicon, use a new output folder.
- **Pickles need this repo importable** (`BetaDistribution`, `OrganisedOutputs`): run from the repo root or set `PYTHONPATH`.
- **Two copies of RALC's metrics exist.** Use the ones under `appendix/` (see `docs/results-guide.md`).
- **Columns named `*_beta_guided_*` in the calibration files are an old run.** The current Beta-Guided results are the five runs in `followup/`.
- `calibration/__main__.py` is an old prototype (10% split). Do not use it for paper results.
- `results*/` and `*.log` are git-ignored. Do not put results to be shared under those names.
- `/hdd` is cleaned regularly: a folder idle for 90 days is deleted (126 GB were lost on 2026-09-17). A `.keep-forever` file exempts a folder.
- The machines are shared. Use only empty GPUs and stop only your own processes.

## Keeping this up to date

After new results: update `paper_materials/`, run `data_archive/summarise.py` and `pack.py` (see `data_archive/README.md`), then edit `docs/results-guide.md`.
Keep this file a short map and put details in `docs/`.
