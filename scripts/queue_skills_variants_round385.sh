#!/usr/bin/env bash
# Run after the ClawArena queue finishes on the selected model host.
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
cd /cpfs01/pnx/power_agent
RUN_DIR=/cpfs01/pnx/power_agent/artifacts/skills_variants_round385_20261026
PY=/cpfs01/pnx/power_agent/artifacts/clawarena_team_env_round305/bin/python
mkdir -p "$RUN_DIR"
exec 9>"$RUN_DIR/queue.lock"
flock -n 9 || { echo 'SkillsBench variant queue already running'; exit 1; }
POLICIES=${POLICIES:-fixed_explore,skills_confirm385,skills_precision385,skills_execution385}
SEED=${SEED:-333}
ENDPOINTS=${ENDPOINTS:-http://127.0.0.1:18600}
IFS=',' read -r -a POLICY_LIST <<< "$POLICIES"
failed=0
for policy in "${POLICY_LIST[@]}"; do
  echo "Starting SkillsBench $policy seed=$SEED full81 concurrency12"
  if "$PY" -u scripts/run_skills_variants_round385.py \
    --model Qwen/Qwen3.5-35B-A3B --run-dir "$RUN_DIR" \
    --benchmark skillsbench --policy "$policy" --seed "$SEED" \
    --endpoints "$ENDPOINTS" --concurrency 12 --per-endpoint-cap 12 --gateway-port 19585 \
    2>&1 | tee -a "$RUN_DIR/skillsbench_${policy}_s${SEED}.queue.log"; then
    echo "Finished $policy"
  else
    echo "Needs attention: $policy; continuing"
    failed=1
  fi
done
exit "$failed"
