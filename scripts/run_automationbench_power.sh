#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${AUTOMATIONBENCH_API_BASE:-}" ]]; then
  echo "Set AUTOMATIONBENCH_API_BASE to a healthy SGLang OpenAI endpoint." >&2
  exit 2
fi

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"

PYTHON_BIN="${AUTOMATIONBENCH_PYTHON:-/usr/bin/python3}"
exec "$PYTHON_BIN" /cpfs01/pnx/power_agent/scripts/run_automationbench_power.py \
  --api-base "$AUTOMATIONBENCH_API_BASE" \
  --output-dir "${AUTOMATIONBENCH_RUN_DIR:-/cpfs01/pnx/automationbench-runs/power-mh-qwen36-1024-unbounded-v6-20260926}" \
  --max-concurrent "${AUTOMATIONBENCH_CONCURRENCY:-8}" \
  --block-size 1024 \
  --block-count 0 \
  --mcmc-steps 4 \
  --alpha 2 \
  --proposal-temperature 0.5 \
  "$@"
