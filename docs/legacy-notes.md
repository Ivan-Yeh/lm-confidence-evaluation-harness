# Notes on the results before the 2026-12-30 rerun

Kept for tracing old numbers. Current results: `docs/results-guide.md`. Checked 2026-12-27 against commit `8fd7bd6`; **[checked]** items were tested on saved data.
Packed copies of the old data are in `data_archive/2_superseded/`.

## Data on disk (2026-12-27) [checked]

- `/hdd/ivny/results` (126.5 GB: samples, grades, Hedged QA runs) was **deleted by lab cleanup on 2026-09-17**.
  The notice says only code-type files were archived; the archive path gave an I/O error from this machine.
  Calibration cannot be re-run from scratch without re-sampling.
- Remaining: `/hdd/ivny/direct_qa_{in,cross}_domain_calibration` and `..._top_k_ablation`, for 4 models
  (gpt-oss-20b, Llama-3.1-8B, Qwen3-8B, Mistral-7B), with test rows only (last 70%).
- Gemma-4-31B, the fifth paper model, has no calibration directory here. Its per-cell metrics survive in
  `rebuttal/ralc-vs-baseline-test/ece_fd_cell_level_long.csv`.
- `/hdd/ivny/re-runs*` is gone; only the summary CSVs in `rebuttal/re-runs*/` remain.
- The cleanup covers directories idle for 90 days; its notice says an empty `.keep-forever` file exempts one.

## Where code or data differ from the paper

1. **Platt input [checked].** Paper: sigmoid(w * logit(mu) + b). Code: `LogisticRegression` on raw `mu`
   (with sklearn's default L2 penalty). Saved outputs match raw `mu`.
2. **Mixed calibration maps [checked].** Four of the 12 saved in-domain cells were produced by 20-bin `hist_bin`,
   not Platt: `mmlu/gpt-oss-20b`, `squadv2/{gpt-oss-20b, Qwen3-8B, Mistral-7B}`. (Residual about 1e-15 for
   hist_bin; Mistral `lc` is a constant map, so either fits.) All saved cross-domain cells are linear in raw `mu`.
3. **Re-scoring sees the target.** `build_linguistic_evaluator_prompts` gives the judges the 20 human cues whose
   means are closest to the *calibrated target mean*. This can pull scores towards the target. It applies to RALC
   and Beta-Guided, but not to `original_lc` or Hedged QA, which use a different prompt with no cues.
4. **Judge ensemble.** `truthful_qa/hedged_qa_unified_lc.yaml` uses gpt-oss-20b in place of Mistral-7B.
5. **30/70 split** is the first 30% in dataset order, unshuffled when `limit=null`; MMLU is ordered by subject.
6. **NOT_ATTEMPTED** grades count as incorrect in the saved runs. Since `e73cc01` (2026-04-27), in-domain code
   drops those rows instead; cross-domain code still counts them as incorrect on the test set.
7. **Clipping.** `su` floors alpha and beta at 1, not 1e-6.
8. **Lexicon source.** `build_lexicon.py` contains only the Claude list. `hedging_word_scores.csv` has 143 entries.

## Rebuttal (`rebuttal/`)

Task briefs are the top-level `.md` files. `re-runs*/` and `lex-size/` hold patched **copies** of the pipeline.

| Directory | Question |
|---|---|
| `re-runs/` | 5 seeds, TruthfulQA, 4 models |
| `re-runs-long/` | Long-form answers, ELI5, 800 questions |
| `lex-size/` | 25/50/75/100% of the lexicon |
| `ralc-vs-baseline-test/` | Significance vs baselines (has a README) |
| `ralc-wang-comparison/` | Wang et al. (2410.04315) |
| `disjoint_llm_eval_{truthful_qa,mmlu}/` | MiniMax-M3 and 10 Claude personas as outside judges |
| `fd_test/`, `concentration_control_test/`, `ensemble_concentration_test/` | Does kappa carry through the rewrite? |
| `llm-human-alignment-var/`, `llm-vs-human/` | Judge spread vs human spread |
| `mmlu-subset-results/` | Per-subject MMLU |

Read these with care:
- `re-runs/truthful_qa_ralc_table.csv`: "Post-RALC" is the calibrated *signal*, not the rewritten text. Rewritten-text
  numbers are the `post_rewritten` rows of `truthful_qa_ece_fd_summary.csv` (gECE 0.19-0.26, against 0.06-0.16).
  `eli5_pre_post_table.csv` is signal space too.
- `disjoint_llm_eval_*`: the main prompts show each judge the pipeline's own estimate and require a score within
  2 or 3 standard deviations of it, and the 50 rows were pre-filtered for agreement. Agreement there is not
  independent evidence. No-hint variants exist in the caches.
- `ralc-wang-comparison/`: regex matching covers only 9-43 of 571 rows per model, so rows are not comparable.
