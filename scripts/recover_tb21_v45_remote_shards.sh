#!/usr/bin/env bash
set -euo pipefail

cd /cpfs01/pnx/power_agent
set -a
source /cpfs01/pnx/terminal-bench-2-1/pnx/.env
set +a
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export NO_PROXY="127.0.0.1,localhost,109.22.128.146,109.22.128.159,agentbay.cn-hangzhou.aliyuncs.com"
export no_proxy="$NO_PROXY"
export PYTHONPATH="/cpfs01/pnx/power_agent:/cpfs01/pnx/terminal-bench-2-1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export LITELLM_LOCAL_MODEL_COST_MAP=True

for endpoint in http://109.22.128.146:18600 http://109.22.128.159:18600; do
  until curl --noproxy '*' --fail --silent --show-error --max-time 5 \
      "$endpoint/v1/models" >/dev/null; do
    sleep 10
  done
done

setsid /cpfs01/pnx/miniconda3/envs/tb2.1/bin/python \
  scripts/run_tb21_v45_distributed_shard.py --shard 2 \
  > logs/tb21_v45_distributed_shard2_r1.log 2>&1 < /dev/null &
echo $! > logs/tb21_v45_distributed_shard2_r1.pid

setsid /cpfs01/pnx/miniconda3/envs/tb2.1/bin/python \
  scripts/run_tb21_v45_distributed_shard.py --shard 3 \
  > logs/tb21_v45_distributed_shard3_r1.log 2>&1 < /dev/null &
echo $! > logs/tb21_v45_distributed_shard3_r1.pid
