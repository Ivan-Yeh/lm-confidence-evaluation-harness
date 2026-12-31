#!/usr/bin/env bash
# Runs the 9 parts (3 judges x 3) on free GPUs of labs 0-3. Never uses a GPU that has anything on it; lab 0's 48 GB card is left out.
S=${SSHDIR%/ssh}; O=/hdd/ivny/lc_prompt_v2/followup/hedged_rescore; D=$(dirname $(readlink -f $0)); PY=~/miniconda3/envs/llm/bin/python
job(){ # lab gpu judge part
  if [ $1 = 0 ]; then W=/home/ivany/lc_prompt_v2/hr; HF=/tmp/ivany_lc_prompt_v2/hf; H=$LAB0_HOST; C=cm0; else W=/hdd/ivny/lc_prompt_v2/hr; HF=/hdd/ivny/hf; v=LAB$1_HOST; H=${!v}; C=cm; [ $1 = 1 ] && C=cm1; fi
  X="ssh -o BatchMode=yes -o ControlMaster=no -o ControlPath=$S/ssh/$C"; n=$3.$4; t0=$(date +%s)
  run="mkdir -p $W/tmp $W/cache $W/home; cd $W; [ \$(nvidia-smi -i $2 --query-gpu=memory.used --format=csv,noheader,nounits) -lt 300 ] || { echo busy; exit 7; }; P=\$(readlink -f ~/miniconda3/envs/llm/bin/python); [ -x /hdd/ivny/lc_prompt_v2/env/bin/python ] && P=/hdd/ivny/lc_prompt_v2/env/bin/python; export HOME=$W/home HF_HUB_OFFLINE=1 XDG_CACHE_HOME=$W/cache VLLM_CACHE_ROOT=$W/cache/vllm TMPDIR=$W/tmp VLLM_NO_USAGE_STATS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$2; unset HF_TOKEN; \$P hedged_worker.py $HF/$3 in$4.pkl $n.pkl"
  if [ $1 = 2 ]; then mkdir -p $W; cp $D/hedged_worker.py $O/in$4.pkl $W/; bash -c "$run" > $S/hr_$n.log 2>&1 </dev/null && cp $W/$n.pkl $O/
  else $X $H "mkdir -p $W" </dev/null && rsync -a -e "$X" $D/hedged_worker.py $O/in$4.pkl $H:$W/ && $X $H "$run" > $S/hr_$n.log 2>&1 </dev/null && rsync -a -e "$X" $H:$W/$n.pkl $O/; fi
  echo "$n lab$1 gpu$2 exit $? $(( $(date +%s)-t0 ))s"; }
M=Mistral-7B-Instruct-v0.3; L=Llama-3.1-8B-Instruct; Q=Qwen3-8B
cd /hdd/ivny/lc_prompt_v2/repo; [ -n "$ONLY" ] || { rm -f $O/*.pkl; CUDA_VISIBLE_DEVICES= $PY $D/hedged_rescore.py split; }
if [ -n "$ONLY" ]; then for x in $ONLY; do job ${x//,/ } & done; else job 3 0 $M 0 & job 3 1 $L 0 & job 3 2 $Q 0 & job 3 3 $M 1 & job 0 1 $L 1 & job 0 2 $Q 1 & job 0 3 $M 2 & job 1 0 $L 2 & job 2 0 $Q 2 & fi; wait
[ $(ls $O/*.[012].pkl | wc -l) = 9 ] && CUDA_VISIBLE_DEVICES= $PY $D/hedged_rescore.py collect && CUDA_VISIBLE_DEVICES= $PY $D/hedged_rescore.py report; echo ALL $?
