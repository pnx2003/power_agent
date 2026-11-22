#!/usr/bin/env bash
set -euo pipefail

cd /cpfs01/pnx/power_agent
finalizer_pid="$(<logs/tb21_v50_finalize.pid)"

finalizer_running() {
  local command
  [[ -r "/proc/$finalizer_pid/cmdline" ]] || return 1
  command="$(tr '\0' ' ' <"/proc/$finalizer_pid/cmdline")"
  [[ "$command" == *"finalize_tb21_v50_reruns.sh"* ]]
}

echo "$(date -u +%FT%TZ) queued: waiting for v50 finalizer pid=$finalizer_pid"
while finalizer_running; do
  sleep 60
done

set -a
source /cpfs01/pnx/terminal-bench-2-1/pnx/.env
set +a
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export NO_PROXY="${NO_PROXY:-${no_proxy:-}},127.0.0.1,localhost,109.22.128.147,agentbay.cn-hangzhou.aliyuncs.com"
export no_proxy="$NO_PROXY"
export PYTHONPATH="/cpfs01/pnx/power_agent:/cpfs01/pnx/terminal-bench-2-1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export LITELLM_LOCAL_MODEL_COST_MAP=True

for endpoint in http://127.0.0.1:8000 http://109.22.128.147:18600; do
  until curl --fail --silent --show-error --max-time 20 "$endpoint/v1/models" >/dev/null; do
    echo "$(date -u +%FT%TZ) endpoint unavailable: $endpoint; retrying in 60s"
    sleep 60
  done
done

: >/tmp/agentbay-session-create-v51.lock
: >logs/tb21_v51_mh4_full_pids.txt
for shard in 0 1; do
  log="logs/tb21_v51_mh4_full_shard${shard}.log"
  setsid /cpfs01/pnx/miniconda3/envs/tb2.1/bin/python \
    -m scripts.run_tb21_v51_mh4_full_shard --shard "$shard" \
    </dev/null >"$log" 2>&1 &
  pid=$!
  echo "$pid" >>logs/tb21_v51_mh4_full_pids.txt
  echo "$(date -u +%FT%TZ) started pid=$pid shard=$shard log=$log"
done
