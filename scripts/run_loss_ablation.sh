#!/usr/bin/env bash
set -euo pipefail
cd /cpfs01/pnx/power_agent
export PYTHONPATH="/cpfs01/pnx/power_agent:/cpfs01/pnx/terminal-bench-2-1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
exec /cpfs01/pnx/miniconda3/envs/tb2.1/bin/python scripts/run_loss_ablation.py "$@"
