#!/usr/bin/env bash
# Independent full ClawArena control/candidate comparison on an existing local server.
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
cd /cpfs01/pnx/power_agent
RUN_DIR=/cpfs01/pnx/power_agent/artifacts/qwen35_newnode_full_round383_20261026
PY=/cpfs01/pnx/power_agent/artifacts/clawarena_team_env_round305/bin/python
mkdir -p "$RUN_DIR"

# Sequential arms each use the complete 19-scenario inventory and 12 concurrent slots.
for policy in fixed_explore ablate_error_types; do
  "$PY" -u scripts/run_qwen36_progress_round378.py \
    --model Qwen/Qwen3.5-35B-A3B --run-dir "$RUN_DIR" \
    --benchmark clawarena --policy "$policy" --seed 222 \
    --endpoints http://127.0.0.1:18600 \
    --concurrency 12 --per-endpoint-cap 12 --gateway-port 19583 \
    2>&1 | tee -a "$RUN_DIR/clawarena_${policy}_s222.queue.log"
done
