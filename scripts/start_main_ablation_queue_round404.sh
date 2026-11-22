#!/usr/bin/env bash
# Run on the assigned model host; never SSHs back to the current machine.
set -euo pipefail
queue_role="${1:-node189}"
case "$queue_role" in local|node189) ;; *) echo 'Use local or node189'; exit 2 ;; esac
cd /cpfs01/pnx/power_agent
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
queue_python=/cpfs01/pnx/power_agent/artifacts/clawarena_team_env_round305/bin/python
queue_folder="artifacts/main_ablation_round404_20261027/$queue_role"
mkdir -p "$queue_folder"
nohup setsid "$queue_python" -u scripts/supervise_main_ablation_round407.py --role "$queue_role" \
    --endpoint "${ENDPOINT:-http://127.0.0.1:18600}" \
    >>"$queue_folder/supervisor.log" 2>&1 </dev/null &
printf '%s\n' "$!" >"$queue_folder/launcher.pid"
printf 'Queue PID: %s\nLog: %s/queue.log\nStatus: %s/status.json\n' "$!" "$queue_folder" "$queue_folder"
