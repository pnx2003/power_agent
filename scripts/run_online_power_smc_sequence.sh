#!/usr/bin/env bash
set -uo pipefail

ROOT=/cpfs01/pnx/power_agent
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT="$ROOT/artifacts/online_power_smc"
MANIFEST="$OUT/job_manifest.tsv"
mkdir -p "$OUT/logs"
set -a
source /cpfs01/pnx/terminal-bench-2-1/pnx/.env
set +a
cd "$ROOT"

printf '# method\tjob_name\tstatus\n' > "$MANIFEST"

run_one() {
  local method=$1
  local job=$2
  shift 2
  set +e
  "$@" >"$OUT/logs/${job}.log" 2>&1
  local rc=$?
  set -e
  local status=completed
  if [[ $rc -ne 0 ]]; then status="failed_rc_${rc}"; fi
  flock "$OUT/manifest.lock" bash -c \
    'printf "%s\t%s\t%s\n" "$1" "$2" "$3" >> "$4"' \
    _ "$method" "$job" "$status" "$MANIFEST"
  flock "$OUT/aggregate.lock" python scripts/aggregate_online_power_smc.py \
    --manifest "$MANIFEST" --output "$OUT"
}

set -e
run_one fixed_power_smc "online-test69-fixed-${STAMP}" \
  python scripts/run_baseline.py --config configs/online_power_smc.yaml \
  --mode fixed_power_smc --split test --attempts 3 \
  --job-name "online-test69-fixed-${STAMP}"

run_one adaptive_power_smc "online-test69-adaptive-${STAMP}" \
  python scripts/run_baseline.py --config configs/online_power_smc.yaml \
  --mode adaptive_power_smc --split test --attempts 3 \
  --job-name "online-test69-adaptive-${STAMP}"

run_one baseline_t05 "online-test69-baseline-t05-${STAMP}" \
  python scripts/run_baseline.py --config configs/baseline_t05_mini.yaml \
  --temperature 0.5 --split test --attempts 3 \
  --job-name "online-test69-baseline-t05-${STAMP}"

run_one iid_rollout "online-test69-iid-${STAMP}" \
  python scripts/run_baseline.py --config configs/online_power_smc.yaml \
  --mode iid_rollout --split test --attempts 3 \
  --job-name "online-test69-iid-${STAMP}"

date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/sequence_finished_at.txt"
