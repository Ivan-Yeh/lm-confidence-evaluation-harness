# Error in Tables 2 and 6: trained on TruthfulQA, tested on MMLU

**What is wrong.** This row was measured from the wrong starting score. The starting score is the error of the
original MMLU answers, so it cannot depend on the training set. Table 8 gives ECE 0.206 and FD 0.930.
This row implies ECE 0.331 and FD 1.075.

**How to see it.** Starting score = absolute change (Table 6) / percentage change (Table 2).

| Metric | Signal | OLD Table 6 (wrong) | OLD Table 2 (wrong) | Implied start | Table 8 start |
|---|---|---|---|---|---|
| FD | LC | 0.2904 ± 0.1946 | 27.01 ± 17.21% | 1.075 | 0.930 |
| FD | TP | 0.5249 ± 0.0658 | 48.81 ± 5.15% | 1.075 | 0.930 |
| FD | SU | 0.6437 ± 0.0766 | 59.87 ± 2.79% | 1.075 | 0.930 |
| ECE | LC | 0.0725 ± 0.0252 | 21.88 ± 7.14% | 0.331 | 0.206 |
| ECE | TP | 0.1994 ± 0.0167 | 60.20 ± 2.59% | 0.331 | 0.206 |
| ECE | SU | 0.2065 ± 0.0184 | 62.34 ± 3.07% | 0.331 | 0.206 |

**Corrected row**, measured from Table 8 (positive = improvement).

| Metric | Signal | Table 6 | Table 2 |
|---|---|---|---|
| FD | LC | 0.3309 ± 0.0860 | 35.57 ± 6.27% |
| FD | TP | 0.4086 ± 0.1050 | 43.91 ± 8.49% |
| FD | SU | 0.5303 ± 0.0979 | 57.00 ± 6.57% |
| ECE | LC | -0.0026 ± 0.0363 (worse) | -1.26 ± 18.43% (worse) |
| ECE | TP | 0.0225 ± 0.0259 | 10.89 ± 12.31% |
| ECE | SU | 0.0480 ± 0.0250 | 23.22 ± 12.03% |

**Effect on the claims.** The old row showed ECE improving for all three signals. After correction, LC is slightly
worse, so "all domain pairs" improve no longer holds for ECE. FD still improves in every pair.

**Cause.** The row changed between the 27 April and 30 April 2026 notebook versions. The result files behind the new
values have not been found, so the reason is unknown. The saved files for four of the five models support Table 8.

**Still open.** Gemma-4-31B's MMLU starting ECE is 0.284 in Table 8 but about 0.148 in the cross-domain runs, and its
raw files are gone. This also affects the SQuAD 2.0 -> MMLU row, which started from ECE 0.179 and FD 0.843; the
corrected tables measure both rows from Table 8. Re-running Gemma on MMLU would settle it.
