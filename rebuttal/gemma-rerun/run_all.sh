#!/usr/bin/env bash
# Gemma-4-31B: lc/tp/su signals -> 3 in-domain + 6 cross-domain calibrations. Usage (repo root): run_all.sh <GPU>
# Finished steps are skipped on a rerun. --re_estimate_lc is deliberately NOT used.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=$1 HF_HOME=/hdd/.cache/huggingface; eval "$(grep '^export HF_TOKEN=' ~/.bashrc)"
P=~/miniconda3/envs/llm/bin/python; R="$P rebuttal/gemma-rerun/run_module.py"; M=google/gemma-4-31B-it; RES=/hdd/ivny/results; LOG=/hdd/ivny/together_batches/gemma-4-31B-it/logs; mkdir -p $LOG
step(){ n=$1; shift; echo "[$(date '+%F %T')] START $n"; "$@" > $LOG/$n.log 2>&1 || { echo "[$(date '+%F %T')] FAILED $n"; tail -5 $LOG/$n.log; exit 1; }; echo "[$(date '+%F %T')] DONE $n"; }
done_dir(){ ls -d $RES/$1/direct_qa_unified_$2/$M/*/ 2>/dev/null | while read d; do [ -f "$d/graded_outputs_0.pkl" ] && echo "${d%/}"; done | tail -1; }
sig(){ [ -n "$(done_dir $1 $2)" ] && { echo "skip $1 $2"; return; }
  for i in $(seq 120); do [ -f "$3/filtered_outputs_0.pkl" ] && break; sleep 15; done; [ -f "$3/filtered_outputs_0.pkl" ] || { echo "FAILED: no samples in $3"; exit 1; }  # never regenerate Gemma answers locally
  step signal_$1_$2 $R lm_conf dataset=$1 task=direct_qa_unified_$2 limit=null rounds=1 qa_model.name=$M qa_model.backend=vllm qa_model.max_tokens=256 qa_model.max_model_len=2048 cache_path=$3
  [ -n "$(done_dir $1 $2)" ] || { echo "FAILED signal $1 $2: no graded file"; exit 1; }; }
for d in truthful_qa mmlu squadv2; do
  sig $d lc /hdd/ivny/together_batches/gemma-4-31B-it/filtered/$d; L=$(done_dir $d lc); sig $d tp $L; sig $d su $L
done
for d in truthful_qa mmlu squadv2; do
  [ -f /hdd/ivny/direct_qa_in_domain_calibration/$d/$M/calibration_performance.csv ] || step in_$d $R calibration.in_domain_calibration --dataset $d --model $M --breakpoint metrics
done
for t in "truthful_qa mmlu" "squadv2 mmlu" "mmlu truthful_qa" "squadv2 truthful_qa" "truthful_qa squadv2" "mmlu squadv2"; do set -- $t
  [ -f /hdd/ivny/direct_qa_cross_domain_calibration/$1--$2/$M/calibration_performance.csv ] || step cross_$1--$2 $R calibration.cross_domain_calibration --train $1 --test $2 --model $M --breakpoint metrics
done
echo "[$(date '+%F %T')] ALL DONE"
