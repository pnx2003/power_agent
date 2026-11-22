#!/usr/bin/env bash
set -euo pipefail
cd /cpfs01/pnx/power_agent
set -a
source /cpfs01/pnx/terminal-bench-2-1/pnx/.env
set +a
export PYTHONPATH="/cpfs01/pnx/power_agent:/cpfs01/pnx/terminal-bench-2-1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
exec /cpfs01/pnx/miniconda3/envs/tb2.1/bin/harbor job start --config "${1:-configs/cumulative_mcmc_full_tb21.json}"
