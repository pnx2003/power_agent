#!/usr/bin/env bash
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"

RUN_ROOT=/cpfs01/pnx/automationbench-runs/matched-null-v4-20260924
BASELINE_JSON="$RUN_ROOT/baseline/public-scored-600.json"
POWER_DIR="$RUN_ROOT/power"
API_BASE=http://109.22.128.147:18600/v1
BENCHMARK_PYTHON=/cpfs01/pnx/co-harness/HarnessForge/external/automationbench-v1.0.6/.venv/bin/python

mkdir -p "$RUN_ROOT/baseline" "$POWER_DIR"

"$BENCHMARK_PYTHON" /cpfs01/pnx/power_agent/scripts/run_automationbench_baseline.py \
  --model Qwen/Qwen3.6-35B-A3B \
  --base-url "$API_BASE" \
  --api chat_completions \
  --domains public \
  --toolset api \
  --max-steps 50 \
  --max-concurrent 8 \
  --save-every 1 \
  --export-json "$BASELINE_JSON" \
  > "$RUN_ROOT/baseline.log" 2>&1 &
BASELINE_PID=$!

/usr/bin/python3 /cpfs01/pnx/power_agent/scripts/run_automationbench_power.py \
  --api-base "$API_BASE" \
  --no-baseline \
  --output-dir "$POWER_DIR" \
  --max-concurrent 4 \
  --block-size 2048 \
  --block-count 96 \
  --mcmc-steps 4 \
  --alpha 2 \
  --proposal-temperature 0.5 \
  > "$RUN_ROOT/power.log" 2>&1 &
POWER_PID=$!

printf 'baseline pid=%s power pid=%s\n' "$BASELINE_PID" "$POWER_PID"
wait "$BASELINE_PID"
wait "$POWER_PID"
