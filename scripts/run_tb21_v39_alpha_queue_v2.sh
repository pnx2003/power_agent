#!/usr/bin/env bash
# Wait for the v38 refill to finish, then run the v39 alpha sweep.
# Health-checks the local SGLang server before each experiment and
# waits (rather than burning through trials) if it is down.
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

# Wait for the v38 refill run to finish (it holds the same concurrency slots).
while pgrep -f '[r]un_tb21_v38_paper_exact_512_full.py' >/dev/null; do
  sleep 300
done

wait_for_sglang() {
  local tries=0
  until curl -s --noproxy '*' --fail --max-time 5 \
      http://127.0.0.1:8000/v1/models >/dev/null 2>&1; do
    tries=$((tries + 1))
    echo "$(date '+%F %T') SGLang on :8000 not healthy (attempt $tries); waiting 300s" >&2
    sleep 300
  done
  echo "$(date '+%F %T') SGLang on :8000 healthy"
}

for alpha in 1.5 3.0 4.0; do
  tag=${alpha/./p}
  log="logs/tb21_v39_paper_exact_alpha${tag}_full.log"
  wait_for_sglang
  /cpfs01/pnx/miniconda3/envs/tb2.1/bin/python \
    scripts/run_tb21_v39_paper_exact_alpha_full.py --alpha "$alpha" \
    >"$log" 2>&1
done

echo "$(date '+%F %T') alpha sweep complete"
