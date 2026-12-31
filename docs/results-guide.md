# Guide to the current results (rerun of 2026-12-30)

Paths starting with `V2/` mean `/hdd/ivny/lc_prompt_v2/`. If that folder is gone, unpack it with `data_archive/unpack.py`.

## Methods and runs

Test set: the 70% of questions not used to fit the calibration map (571 TruthfulQA, 9,829 MMLU, 8,311 SQuAD; up to 4 fewer for some models).

| Method | What it does | Runs | What differs between runs |
|---|---|---|---|
| Original | The model's own answer | 5 (0-4) | judge scores |
| Hedged QA | The model is asked to answer with hedging | 5 (0-4) | judge scores |
| RALC, in-domain | Rewrites the answer with hedges retrieved for the calibrated Beta distribution | 5 (0-4) | judge scores |
| Scalar | As RALC, but hedges are retrieved by mean only and each answer gets one number (no distribution, so no gECE or FD) | 5 (0-4) | judge scores |
| Direct Beta-Guided | The rewriter is given alpha and beta, no retrieved hedges | 5 (1-5) | **rewrites and** judge scores |
| RALC, cross-domain | Calibration map fitted on another dataset | 1 (run 0) | - |

Each original or Hedged QA answer gets 3 scores (3 judges x 1), each rewrite 9 (3 judges x 3). Judges: Qwen3-8B, Llama-3.1-8B, Mistral-7B.

**Judge prompt:** all results here were scored with `rebuttal/lc-prompt-rerun/judge_prompt_2026-12-30_mean_only.txt`. On 2026-12-31 each phrase's SD was added to the prompt in the code, and the results were not rescored. In a test on 2,106 texts, old vs new: error against human ratings 12.9 vs 13.6 (0-100 scale), correlation .775 vs .799, distance of rewrites from the calibrated target 8.4 vs 9.9. Do not mix scores from the two prompts.

## Metrics

- **gECE**: calibration error of the whole confidence distribution. **ECE**: standard, 10 bins on the mean. **FD**: faithfulness divergence, `(a+b) * KL(Beta(a+y, b+1-y) || Beta(a, b))`. Lower is better.
- **AUROC** ranks answers by mean confidence, **dAUROC** by the distribution. Higher is better.
- Beta fit (`fit_beta`): the paper's appendix rules. Unbiased variance, kappa within [0.01, 1000], a single observation gets 0.01.

## Tables and figures

| File in `paper_materials/` | Data | Built by (`rebuttal/lc-prompt-rerun/report/`) |
|---|---|---|
| `tables/table_cross_domain_{pct,value}_change` (Tables 2, 6) | run 0 | `tables.py` |
| `tables/table_detailed_in_domain_vs_hedged_qa` (Table 8) | five runs, +/- = SD over runs | `tables.py` |
| `tables/table_scalar_baseline` | five-run means | `tables.py` |
| `tables/table_scoring_stability`, `table_correctness_change` | five runs; Beta-Guided only for correctness | `tables_extra.py` |
| `tables/table_signal_auroc`, `table_ralc_auroc` | run 0 | `tables_extra.py` |
| `figs/calibration_performance_baselines_comparison` | FD and gECE: five-run means. Entailment and correlation: run 0, Beta-Guided five runs | `charts.py` |
| `figs/signal_beta_linguistic_confidence_propagation` | Beta-Guided run 1 | `charts.py` |
| `figs/{in_domain_*,h2_*,summary_cross_domain_advantage,signal_linguistic_*}` | run 0 | `charts.py` |
| `figs/response_level_confidence_std_distributions` | run 0 | `std_figure.py` |

Not redone in the rerun: lexicon, judge-vs-human figures, top-k and calibration-map ablations.

```
cd rebuttal/lc-prompt-rerun/report        # writes drafts to out_new/; copy to paper_materials/ after checking
python tables.py --out out_new
python tables_extra.py --out out_new
python charts.py --out out_new --entailment-csv /hdd/ivny/lc_prompt_v2/followup/entailment_beta_five_runs.csv
```

In the draft folder Tables 2, 6 and 8 are called `table2_pct`, `table6_value` and `table8_detailed`.

**What +/- means differs by table.** Tables 2 and 6: bootstrap standard error over the five models, although the captions say std. Scalar table: the same, and its caption says so.
Table 8 and the stability table: SD over runs. AUROC tables: SD over models.

## Files

| Path | Contents |
|---|---|
| `V2/results/<ds>/<task>/<model>/` | Question answering: samples, clusters, grades, signals. Tasks: `direct_qa_unified_{lc,tp,su}`, `hedged_qa_unified_lc` |
| `V2/before/`, `V2/before30/` | Judge scores of the original answers (test 70%, calibration 30%) |
| `V2/direct_qa_{in,cross}_domain_calibration/` | RALC run 0 as produced: hedges, rewrites, scores |
| **`V2/appendix/direct_qa_*`** | **The same runs with Betas and metrics recomputed by the appendix rules. Use these.** |
| `V2/scalar_baseline/<ds>/<model>/` | Scalar baseline, run 0 |
| `V2/followup/rescore/<ds>/<model>.pkl` | Runs 1-4 of original, RALC, scalar: `scores[method]` is answers x 4 runs x scores (3 or 9) |
| `V2/followup/hedged_rescore/` | Runs 1-4 of Hedged QA |
| `V2/followup/beta_rerun/rewrites_scores.pkl` | Beta-Guided: `cells` [(dataset, model, signal, n)], `rewrites` N x 5, `scores` N x 5 x 9; rows follow `cells`, then the row order of `calibration_details` |
| `V2/followup/regrade/<ds>/<model>.pkl` | Correctness of original, RALC and scalar rewrites, graded again (its `beta_guided_*` columns are the old run) |
| `V2/followup/beta_{grade,entail}/` | Correctness and entailment of the five Beta-Guided runs |
| `V2/followup/*.csv` | Metrics per dataset, model, method and run |
| `V2/map_analysis*.csv`, `V2/why_cross*` | Why cross-domain sometimes beats in-domain |

Columns of `calibration_details.{pkl,csv}` and `calibration_performance.csv` (`{s}` = lc, tp or su):

| Column | Meaning |
|---|---|
| `original_{s}` | Signal before calibration. `original_lc` is "before" in every table, whatever the signal |
| `calibrated_{s}` | The signal after the calibration map (**not** the rewritten text) |
| `calibrated_{s}_hedging_words`, `_rewritten_response` | Retrieved hedges; RALC's text |
| `calibrated_{s}_rewritten_lc` | Judges' confidence in RALC's text. This is "after" in the tables |
| `calibrated_{s}_beta_guided_*` | Superseded Beta-Guided run. Do not use |

## Scripts in `rebuttal/lc-prompt-rerun/`

| Script | Purpose |
|---|---|
| `scalar_baseline.py`, `hedged.py` | Scalar and Hedged QA baselines |
| `followup.py` | `regrade` (correctness), `rescore` (runs 1-4), `report` |
| `hedged_rescore.py`, `hedged_run.sh` | Hedged QA runs 1-4 |
| `beta_rerun.py`, `beta_extra.py` | Beta-Guided: rewriting and scoring; correctness and entailment |
| `recompute_appendix.py`, `fd_stable.py` | Appendix Beta rules for all saved results; FD without rounding error |
| `figure_inputs.py` | Hedged QA on the test rows; entailment |
| `map_analysis.py`, `map_figures.py`, `why_cross*.py` | Cross-domain analysis |
| `sched.py`, `server.py`, `client.py`, `lab0_helper.py`, others | GPU scheduling for that rerun |

- The rerun used a copy of the repo at `V2/repo`. It equals this repo plus `run_copy.patch` (output folder, and " ." for empty answers) and `run_module.py`.
- The multi-machine scripts read `LAB<n>_HOST` (user@host) and `SSHDIR` (folder with open ssh control sockets) from the environment.

## Known limits

- RALC's and the scalar baseline's rewrites were made before kappa was capped; only their metrics were recomputed. Beta-Guided was rewritten with capped Betas.
- Hedge retrieval draws 300 unseeded samples, so a repeat picks about 1 of 5 hedges differently.
- The code passes the raw mean to logistic regression; the paper writes logit(mean).
- `su` floors alpha and beta at 1, not 1e-6.
- Beta-Guided's prompt says "suggested by the confidence profile". Runs before 2026-12-30 said "hedging words".

## Lexicon (`linguistic_confidence_lexicon/`)

`build_lexicon.py` -> `hedging_lexicon.csv` (2,880 sentences) -> `build_confidence.py` -> `confidence_scores.*` -> `build_distributions.py` -> `hedging_word_scores.csv`
(143 entries, **the retrieval lexicon**). `hedging_word_aggregated.csv` holds *human* scores (133 entries); the current judge prompt does not use them.
