#!/usr/bin/env bash
set -euo pipefail
cd /cpfs01/pnx/power_agent

set -a
source /cpfs01/pnx/terminal-bench-2-1/pnx/.env
set +a
export CUDA_VISIBLE_DEVICES=0,1,2,3
export NO_PROXY="${NO_PROXY:-${no_proxy:-}},127.0.0.1,localhost,agentbay.cn-hangzhou.aliyuncs.com"
export no_proxy="$NO_PROXY"
export PYTHONPATH="/cpfs01/pnx/power_agent:/cpfs01/pnx/terminal-bench-2-1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export LITELLM_LOCAL_MODEL_COST_MAP=True

curl --noproxy '*' --fail --silent --show-error --max-time 10 \
  http://127.0.0.1:8000/v1/models >/dev/null

if ! ps -eo args= | awk '
  /[s]glang serve/ && /--port 8000([[:space:]]|$)/ && /--tp-size 4([[:space:]]|$)/ { found=1 }
  END { exit !found }
'; then
  echo 'Port 8000 is not served by the expected four-GPU TP=4 model.' >&2
  exit 1
fi

exec /cpfs01/pnx/miniconda3/envs/tb2.1/bin/python \
  scripts/run_tb21_v30_full_4gpu.py
