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

mkdir -p logs
while pgrep -f '[r]un_tb21_v38_paper_exact_512_full.py' >/dev/null; do
  sleep 300
done

for alpha in 1.5 3.0 4.0; do
  tag=${alpha/./p}
  log="logs/tb21_v39_paper_exact_alpha${tag}_full.log"
  /cpfs01/pnx/miniconda3/envs/tb2.1/bin/python \
    scripts/run_tb21_v39_paper_exact_alpha_full.py --alpha "$alpha" \
    >"$log" 2>&1
done
