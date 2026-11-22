#!/usr/bin/env bash
set -euo pipefail
if (( $# == 0 )); then
  set -- http://127.0.0.1:8001 http://127.0.0.1:8002
fi
exec /usr/local/bin/sglang-router launch \
  --host 0.0.0.0 --port "${ROUTER_PORT:-8000}" \
  --worker-urls "$@" --policy power_of_two \
  --request-timeout-secs 3600 --disable-retries \
  --prometheus-host 127.0.0.1 --prometheus-port "${ROUTER_METRICS_PORT:-29000}" \
  --health-check-interval-secs 10 --log-level info
