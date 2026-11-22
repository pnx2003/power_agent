#!/usr/bin/env bash
set -uo pipefail

ROOT=/cpfs01/pnx/power_agent
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
JOB="online-test69-fixed-single-${STAMP}"
LOG="$ROOT/artifacts/online_power_smc/logs/${JOB}.log"
mkdir -p "$ROOT/artifacts/online_power_smc/logs"
set -a
source /cpfs01/pnx/terminal-bench-2-1/pnx/.env
set +a
cd "$ROOT"
exec python scripts/run_baseline.py \
  --config configs/online_power_smc.yaml \
  --mode fixed_power_smc \
  --split test \
  --attempts 1 \
  --job-name "$JOB"
