#!/usr/bin/env bash
set -euo pipefail

cd /cpfs01/pnx/power_agent
set -a
source /cpfs01/pnx/terminal-bench-2-1/pnx/.env
set +a
: "${AGENTBAY_API_KEY:?AGENTBAY_API_KEY must be set by the TB2.1 environment file}"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export NO_PROXY="${NO_PROXY:-${no_proxy:-}},127.0.0.1,localhost,agentbay.cn-hangzhou.aliyuncs.com"
export no_proxy="$NO_PROXY"
export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
export PYTHONPATH="/cpfs01/pnx/power_agent:/cpfs01/pnx/terminal-bench-2-1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export LITELLM_LOCAL_MODEL_COST_MAP=True

exec /cpfs01/pnx/miniconda3/envs/tb2.1/bin/python -u \
  scripts/run_tb21_v58_local_tp8_refill.py "$@"
