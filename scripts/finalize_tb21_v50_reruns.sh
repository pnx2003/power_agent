#!/usr/bin/env bash
set -euo pipefail

cd /cpfs01/pnx/power_agent
pid_file="logs/tb21_v50_invalid_rerun_pids.txt"
while read -r pid; do
  while kill -0 "$pid" 2>/dev/null; do
    sleep 60
  done
done <"$pid_file"

export PYTHONPATH="/cpfs01/pnx/power_agent:/cpfs01/pnx/terminal-bench-2-1${PYTHONPATH:+:$PYTHONPATH}"
/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python -m scripts.merge_tb21_v50_reruns

remaining="$(/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python -c \
  'import json; print(json.load(open("jobs/exact-token-trajectory-v50-valid-merged-20260921/MERGE_MANIFEST.json"))["counts"]["rerun"])')"
if [[ "$remaining" == "0" ]]; then
  gio trash \
    jobs/exact-token-trajectory-v50-invalid-rerun-local-20260921 \
    jobs/exact-token-trajectory-v50-invalid-rerun-remote-147-20260921
  echo "All 89 valid results merged; temporary rerun shards moved to trash."
else
  echo "$remaining rerun result(s) remain invalid; preserving rerun shards for recovery."
fi
