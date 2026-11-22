#!/usr/bin/env bash
# Append to the existing node-local ClawArena queue without overlapping workloads.
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
cd /cpfs01/pnx/power_agent
RUN_DIR=/cpfs01/pnx/power_agent/artifacts/claw_followup_round386_20261026
PY=/cpfs01/pnx/power_agent/artifacts/clawarena_team_env_round305/bin/python
mkdir -p "$RUN_DIR"
exec 9>"$RUN_DIR/queue.lock"
flock -n 9 || { echo 'This follow-up queue is already running'; exit 1; }
exec 8>/cpfs01/pnx/power_agent/artifacts/gated_recovery_round384_20261026/queue.lock
echo 'Waiting for the current ClawArena/SkillsBench chain to release this node'
flock 8
SEED=${SEED:-333}
POLICIES=${POLICIES:-claw_focus386,claw_temperature386,claw_loop_escape386,claw_loop_focus386,claw_precision386,action_cool_presence0,fixed_t080_p050}
if [[ "$SEED" != 333 ]]; then POLICIES="fixed_explore,$POLICIES"; fi
IFS=',' read -r -a POLICY_LIST <<< "$POLICIES"
failed=0
for policy in "${POLICY_LIST[@]}"; do
  if "$PY" - "$RUN_DIR/jobs/clawarena_${policy}_s${SEED}/terminal.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
x = json.loads(p.read_text()) if p.exists() else {}
sys.exit(0 if x.get('phase') == 'finished' and x.get('completed_units') == 19 else 1)
PY
  then
    echo "Retaining completed $policy seed=$SEED"
    continue
  fi
  echo "Starting $policy seed=$SEED full19 concurrency12"
  if "$PY" -u scripts/run_claw_variants_round386.py \
    --model Qwen/Qwen3.5-35B-A3B --run-dir "$RUN_DIR" \
    --benchmark clawarena --policy "$policy" --seed "$SEED" \
    --endpoints http://127.0.0.1:18600 --concurrency 12 --per-endpoint-cap 12 --gateway-port 19586 \
    2>&1 | tee -a "$RUN_DIR/clawarena_${policy}_s${SEED}.queue.log"; then
    echo "Finished $policy"
  else
    echo "Needs attention: $policy; continuing to next arm"
    failed=1
  fi
done
"$PY" scripts/report_claw_followup_round386.py
exit "$failed"
