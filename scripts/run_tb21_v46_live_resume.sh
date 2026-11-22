#!/usr/bin/env bash
set -euo pipefail

cd /cpfs01/pnx/power_agent
set -a
source /cpfs01/pnx/terminal-bench-2-1/pnx/.env
set +a

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export NO_PROXY="${NO_PROXY:-${no_proxy:-}},127.0.0.1,localhost,109.22.128.146,109.22.128.159,agentbay.cn-hangzhou.aliyuncs.com"
export no_proxy="$NO_PROXY"
export PYTHONPATH="/cpfs01/pnx/power_agent:/cpfs01/pnx/terminal-bench-2-1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export LITELLM_LOCAL_MODEL_COST_MAP=True

mkdir -p logs

for endpoint in \
  http://127.0.0.1:8000 \
  http://127.0.0.1:18600 \
  http://109.22.128.146:18600 \
  http://109.22.128.159:18600; do
  curl --fail --silent --show-error --max-time 10 "$endpoint/v1/models" >/dev/null
done

for shard in 0 1 2 3; do
  log="logs/tb21_v46_live_resume_shard${shard}.log"
  setsid /cpfs01/pnx/miniconda3/envs/tb2.1/bin/python \
    -m scripts.run_tb21_v46_live_resume_shard --shard "$shard" \
    </dev/null >"$log" 2>&1 &
  echo "$! shard=$shard log=$log"
done
