#!/usr/bin/env bash
set -euo pipefail

cd /cpfs01/pnx/power_agent
set -a
source /cpfs01/pnx/terminal-bench-2-1/pnx/.env
set +a
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export NO_PROXY="127.0.0.1,localhost,agentbay.com,.agentbay.com"
export no_proxy="$NO_PROXY"
export PYTHONPATH="/cpfs01/pnx/power_agent:/cpfs01/pnx/terminal-bench-2-1"

exec /cpfs01/pnx/miniconda3/envs/tb2.1/bin/python \
  scripts/run_tb21_v57_mh4_long_cache.py "$@"
