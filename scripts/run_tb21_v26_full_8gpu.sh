#!/usr/bin/env bash
set -euo pipefail
cd /cpfs01/pnx/power_agent

set -a
source /cpfs01/pnx/terminal-bench-2-1/pnx/.env
set +a
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NO_PROXY="${NO_PROXY:-${no_proxy:-}},127.0.0.1,localhost,agentbay.cn-hangzhou.aliyuncs.com"
export no_proxy="$NO_PROXY"
export PYTHONPATH="/cpfs01/pnx/power_agent:/cpfs01/pnx/terminal-bench-2-1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export LITELLM_LOCAL_MODEL_COST_MAP=True

# Use the existing Qwen3.6-35B-A3B service with tensor parallelism across GPUs 0-7.
curl --noproxy '*' --fail --silent --show-error --max-time 10 \
  http://127.0.0.1:8000/v1/models >/dev/null

exec /cpfs01/pnx/miniconda3/envs/tb2.1/bin/harbor job start \
  --config configs/artifact_mcmc_v26_full_8gpu.json \
  --n-concurrent 24 --n-concurrent-agents 24
