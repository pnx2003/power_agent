#!/usr/bin/env bash
set -euo pipefail

cd /cpfs01/pnx/power_agent
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

current_runner='^/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python -u scripts/run_tb21_v(58|59|60|61)_'
echo "$(date -u +%FT%TZ) waiting for current TB2.1 runners"
while pgrep -f "$current_runner" >/dev/null; do
  sleep 300
done

echo "$(date -u +%FT%TZ) current batch ended; starting v62 unbounded 1024-token stages"
exec /cpfs01/pnx/miniconda3/envs/tb2.1/bin/python -u scripts/run_tb21_v62_1024_unbounded_full.py
