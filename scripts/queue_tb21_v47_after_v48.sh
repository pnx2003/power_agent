#!/usr/bin/env bash
set -euo pipefail

cd /cpfs01/pnx/power_agent
mapfile -t recovery_pids <logs/tb21_v49_recovery_pids.txt

recovery_running() {
  local pid command
  for pid in "${recovery_pids[@]}"; do
    if [[ -r "/proc/$pid/cmdline" ]]; then
      command="$(tr '\0' ' ' <"/proc/$pid/cmdline")"
      if [[ "$command" == *"run_tb21_v49_recovery_shard"* ]]; then
        return 0
      fi
    fi
  done
  return 1
}

echo "$(date -u +%FT%TZ) queued: waiting for local recovery and remote-147 refill"
while recovery_running; do
  sleep 300
done

/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python -m scripts.merge_tb21_v48_valid
gio trash \
  /cpfs01/pnx/power_agent/jobs/exact-token-trajectory-v48-infra-refill-local-gpu03-20260920 \
  /cpfs01/pnx/power_agent/jobs/exact-token-trajectory-v48-infra-refill-local-gpu47-20260920 \
  /cpfs01/pnx/power_agent/jobs/exact-token-trajectory-v49-recovery-local-gpu03-20260921 \
  /cpfs01/pnx/power_agent/jobs/exact-token-trajectory-v49-recovery-local-gpu47-20260921 \
  /cpfs01/pnx/power_agent/jobs/exact-token-trajectory-v49-recovery-remote-147-20260921
echo "$(date -u +%FT%TZ) consolidated all sampling-2 results and trashed staging directories"

set -a
source /cpfs01/pnx/terminal-bench-2-1/pnx/.env
set +a
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export NO_PROXY="${NO_PROXY:-${no_proxy:-}},127.0.0.1,localhost,agentbay.cn-hangzhou.aliyuncs.com"
export no_proxy="$NO_PROXY"
export PYTHONPATH="/cpfs01/pnx/power_agent:/cpfs01/pnx/terminal-bench-2-1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export LITELLM_LOCAL_MODEL_COST_MAP=True

for endpoint in http://127.0.0.1:8000 http://127.0.0.1:18600; do
  curl --fail --silent --show-error --max-time 10 "$endpoint/v1/models" >/dev/null
done

for shard in 0 1; do
  log="logs/tb21_v47_mh4_full_shard${shard}.log"
  setsid /cpfs01/pnx/miniconda3/envs/tb2.1/bin/python \
    -m scripts.run_tb21_v47_mh4_resume_shard --shard "$shard" \
    </dev/null >"$log" 2>&1 &
  echo "$(date -u +%FT%TZ) started pid=$! shard=$shard log=$log"
done
