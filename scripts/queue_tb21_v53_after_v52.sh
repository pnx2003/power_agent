#!/usr/bin/env bash
set -euo pipefail

cd /cpfs01/pnx/power_agent

runner_active() {
  local pid="$1"
  local command
  [[ -r "/proc/$pid/cmdline" ]] || return 1
  command="$(tr '\0' ' ' <"/proc/$pid/cmdline")"
  [[ "$command" == *"run_tb21_v52_mh2_selected_full_shard"* ]]
}

mapfile -t pids < <(for file in logs/tb21_v52_mh2_selected_full_shard{0,1}.pid; do cat "$file"; done)
echo "$(date -u +%FT%TZ) queued: waiting for v52 pids=${pids[*]}"
while :; do
  active=0
  for pid in "${pids[@]}"; do
    if runner_active "$pid"; then
      active=1
      break
    fi
  done
  (( active )) || break
  sleep 60
done

echo "$(date -u +%FT%TZ) v52 finished; launching v53 mh4"
exec bash scripts/launch_tb21_v53_mh4_selected_full.sh
