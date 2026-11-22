#!/usr/bin/env bash
set -euo pipefail

cd /cpfs01/pnx/power_agent

v46_pids=(3095290 3095291 3095292 3095293)
v46_markers=(
  'run_tb21_v46_live_resume_shard --shard 0'
  'run_tb21_v46_live_resume_shard --shard 1'
  'run_tb21_v46_live_resume_shard --shard 2'
  'run_tb21_v46_live_resume_shard --shard 3'
)

v46_running() {
  local index pid marker command
  for index in 0 1 2 3; do
    pid="${v46_pids[$index]}"
    marker="${v46_markers[$index]}"
    if [[ -r "/proc/$pid/cmdline" ]]; then
      command="$(tr '\0' ' ' <"/proc/$pid/cmdline")"
      if [[ "$command" == *"$marker"* ]]; then
        return 0
      fi
    fi
  done
  return 1
}

echo "$(date -u +%FT%TZ) queued: waiting for all v46 shard processes"
while v46_running; do
  sleep 300
done

/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python - <<'PY'
import json
from pathlib import Path

expected = {
    "exact-token-trajectory-v46-live-resume-local-gpu03-20260920": 12,
    "exact-token-trajectory-v46-live-resume-local-gpu47-20260920": 11,
    "exact-token-trajectory-v46-live-resume-remote-146-20260920": 12,
    "exact-token-trajectory-v46-live-resume-remote-159-20260920": 12,
}
for name, count in expected.items():
    root = Path("jobs") / name
    finished = 0
    for path in root.glob("*/result.json"):
        if json.loads(path.read_text()).get("finished_at"):
            finished += 1
    if finished != count:
        raise SystemExit(f"Refusing to start v47: {name} has {finished}/{count} finished")
print("v46 completion validated: 47/47")
PY

set -a
source /cpfs01/pnx/terminal-bench-2-1/pnx/.env
set +a
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export NO_PROXY="${NO_PROXY:-${no_proxy:-}},127.0.0.1,localhost,109.22.128.146,109.22.128.159,agentbay.cn-hangzhou.aliyuncs.com"
export no_proxy="$NO_PROXY"
export PYTHONPATH="/cpfs01/pnx/power_agent:/cpfs01/pnx/terminal-bench-2-1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export LITELLM_LOCAL_MODEL_COST_MAP=True

for endpoint in \
  http://127.0.0.1:8000 \
  http://127.0.0.1:18600 \
  http://109.22.128.146:18600 \
  http://109.22.128.159:18600; do
  curl --fail --silent --show-error --max-time 10 "$endpoint/v1/models" >/dev/null
done

for shard in 0 1 2 3; do
  log="logs/tb21_v47_mh4_resume_shard${shard}.log"
  setsid /cpfs01/pnx/miniconda3/envs/tb2.1/bin/python \
    -m scripts.run_tb21_v47_mh4_resume_shard --shard "$shard" \
    </dev/null >"$log" 2>&1 &
  echo "$(date -u +%FT%TZ) started pid=$! shard=$shard log=$log"
done
