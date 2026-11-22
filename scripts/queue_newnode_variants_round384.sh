#!/usr/bin/env bash
# Full19 scenarios per arm, sequential arms, twelve concurrent model slots.
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
cd /cpfs01/pnx/power_agent
RUN_DIR=/cpfs01/pnx/power_agent/artifacts/gated_recovery_round384_20261026
PY=/cpfs01/pnx/power_agent/artifacts/clawarena_team_env_round305/bin/python
mkdir -p "$RUN_DIR"
exec 9>"$RUN_DIR/queue.lock"
flock -n 9 || { echo 'This variant queue is already running'; exit 1; }
POLICIES=${POLICIES:-fixed_explore,action_presence0,confirm_mild384,single_mild384,action_release384,cool_confirm384}
SEEDS=${SEEDS:-333}
IFS=',' read -r -a POLICY_LIST <<< "$POLICIES"
IFS=',' read -r -a SEED_LIST <<< "$SEEDS"
failed=0
for seed in "${SEED_LIST[@]}"; do
  for policy in "${POLICY_LIST[@]}"; do
    if "$PY" - "$RUN_DIR/jobs/clawarena_${policy}_s${seed}/terminal.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
x = json.loads(p.read_text()) if p.exists() else {}
sys.exit(0 if x.get('phase') == 'finished' and x.get('completed_units') == 19 else 1)
PY
    then
      echo "Already finished $policy seed=$seed; retaining existing results"
      continue
    fi
    echo "Starting $policy seed=$seed full19 concurrency12"
    if "$PY" -u scripts/run_gated_recovery_round384.py \
      --model Qwen/Qwen3.5-35B-A3B --run-dir "$RUN_DIR" \
      --benchmark clawarena --policy "$policy" --seed "$seed" \
      --endpoints http://127.0.0.1:18600 --concurrency 12 --per-endpoint-cap 12 \
      --gateway-port 19584 \
      2>&1 | tee -a "$RUN_DIR/clawarena_${policy}_s${seed}.queue.log"; then
      echo "Finished $policy seed=$seed"
    else
      echo "Needs attention: $policy seed=$seed; continuing to next arm"
      failed=1
    fi
  done
done
"$PY" scripts/report_gated_recovery_round384.py
exit "$failed"
