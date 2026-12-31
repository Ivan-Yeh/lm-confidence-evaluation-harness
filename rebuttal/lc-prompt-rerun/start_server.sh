#!/usr/bin/env bash
# start_server.sh <slot> <gpu> <model folder>; starts only if nobody is using the GPU
R=/hdd/ivny/lc_prompt_v2; W=$R/srv/$1; export UTIL=$(cat $R/util 2>/dev/null || echo .92)
[ -f /hdd/ivny/hf/.ready ] || { echo no-weights; exit 1; }
[ "$(nvidia-smi -i $2 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 300 ] && [ -z "$(nvidia-smi -i $2 --query-compute-apps=pid --format=csv,noheader)" ] || [ "$FORCE" = shared-with-our-nli ] || { echo busy; exit 1; }
mkdir -p $W/inbox $W/outbox $R/tmp $R/cache/config; rm -f $W/stop $W/ready $W/inbox/* $W/outbox/*
cd $R/repo; export HF_HOME=$R/hf_home XDG_CACHE_HOME=$R/cache VLLM_CACHE_ROOT=$R/cache/vllm XDG_CONFIG_HOME=$R/cache/config TMPDIR=$R/tmp TIKTOKEN_CACHE_DIR=$R/cache VLLM_NO_USAGE_STATS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$2; unset HF_TOKEN
PY=$(readlink -f ~/miniconda3/envs/llm/bin/python); export HOME=$R/home TRITON_CACHE_DIR=$R/cache/triton CUDA_CACHE_PATH=$R/cache/nv; mkdir -p $HOME   # the home quota on lab 3 is full
[ -x $R/env/bin/python ] && PY=$R/env/bin/python   # lab 1: its own environment crashes in vLLM
setsid nohup $PY rebuttal/lc-prompt-rerun/server.py $1 $3 > $W/log 2>&1 < /dev/null & echo $! > $W/pid; echo started $1 $3
