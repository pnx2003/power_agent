#!/usr/bin/env bash
set -euo pipefail

cd /cpfs01/pnx/power_agent
set -a
source /cpfs01/pnx/terminal-bench-2-1/pnx/.env
set +a
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export NO_PROXY="${NO_PROXY:-${no_proxy:-}},127.0.0.1,localhost,109.22.128.147,agentbay.cn-hangzhou.aliyuncs.com"
export no_proxy="$NO_PROXY"
export PYTHONPATH="/cpfs01/pnx/power_agent:/cpfs01/pnx/terminal-bench-2-1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export LITELLM_LOCAL_MODEL_COST_MAP=True

for endpoint in \
  http://127.0.0.1:8000 \
  http://127.0.0.1:18600 \
  http://109.22.128.147:18600; do
  curl --fail --silent --show-error --max-time 10 "$endpoint/v1/models" >/dev/null
done

: >logs/tb21_v49_recovery_pids.txt
for shard in 0 1 2; do
  log="logs/tb21_v49_recovery_shard${shard}.log"
  setsid /cpfs01/pnx/miniconda3/envs/tb2.1/bin/python \
    -m scripts.run_tb21_v49_recovery_shard --shard "$shard" \
    </dev/null >"$log" 2>&1 &
  pid=$!
  echo "$pid" >>logs/tb21_v49_recovery_pids.txt
  echo "$pid shard=$shard log=$log"
done

setsid scripts/queue_tb21_v47_after_v48.sh \
  </dev/null >logs/tb21_v47_after_v48_queue.log 2>&1 &
echo "$!" >logs/tb21_v47_queue_pid.txt
echo "$! queue_log=logs/tb21_v47_after_v48_queue.log"
