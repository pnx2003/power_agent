#!/usr/bin/env bash
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
cd /cpfs01/pnx/power_agent
exec /usr/bin/python3 -u scripts/guard_day_queue_round388.py --role newnode
