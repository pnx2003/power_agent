#!/usr/bin/env bash
set -euo pipefail
cd /cpfs01/pnx/power_agent
set -a
source /cpfs01/pnx/terminal-bench-2-1/pnx/.env
set +a
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export PYTHONPATH="${V78_SOURCE_SNAPSHOT:-/cpfs01/pnx/power_agent}:/cpfs01/pnx/power_agent:/cpfs01/pnx/terminal-bench-2-1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export LITELLM_LOCAL_MODEL_COST_MAP=True
cd "${V78_SOURCE_SNAPSHOT:-/cpfs01/pnx/power_agent}"
exec /cpfs01/pnx/miniconda3/envs/tb2.1/bin/python -m scripts.run_tb21_v78_diagnostics "$@"
