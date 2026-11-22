#!/usr/bin/env bash
# Run on an allocated eight-GPU node. No scheduler submission is performed here.
# Usage: bash scripts/queue_qwen36_progress_round378.sh method|missing-base|all
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

ROOT=/cpfs01/pnx/power_agent
MODEL_PATH=/cpfs01/models/Qwen/Qwen3.6-35B-A3B
PY=/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python
RUNNER="$ROOT/scripts/run_qwen36_progress_round378.py"
MODE=${1:-all}
SEED=${SEED:-111}
CONCURRENCY=${CONCURRENCY:-8}
BENCHMARKS=${BENCHMARKS:-terminalbench,skillsbench,clawarena}
SERVE_PORT=${SERVE_PORT:-18620}
GATEWAY_PORT=${GATEWAY_PORT:-19578}
SGLANG_BIN=${SGLANG_BIN:-/usr/local/bin/sglang}
RUN_DIR="$ROOT/artifacts/qwen36_progress_round378_20261025"
mkdir -p "$RUN_DIR"
cd "$ROOT"

case "$MODE" in
  method) POLICIES=(typed_adaptive_stall) ;;
  missing-base) POLICIES=(fixed_base fixed_explore) ;;
  all) POLICIES=(typed_adaptive_stall fixed_base fixed_explore) ;;
  *) echo "Usage: $0 method|missing-base|all" >&2; exit 2 ;;
esac

SERVER_PID=
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Set ENDPOINTS to use servers provisioned separately; otherwise serve locally.
if [[ -z "${ENDPOINTS:-}" ]]; then
  "$PY" - "$MODEL_PATH" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
index = json.loads((p/'model.safetensors.index.json').read_text())
missing = [name for name in set(index['weight_map'].values()) if not (p/name).is_file()]
if missing:
    raise SystemExit('Missing Qwen3.6 weight shards: '+str(missing))
PY
  export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
  "$SGLANG_BIN" serve --model-path "$MODEL_PATH" \
    --served-model-name Qwen/Qwen3.6-35B-A3B \
    --host 0.0.0.0 --port "$SERVE_PORT" --tp-size 8 --dtype bfloat16 \
    --mem-fraction-static 0.72 --context-length 262144 \
    --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
    --enable-cache-report --max-running-requests 8 --max-queued-requests 128 \
    > "$RUN_DIR/serve-${SERVE_PORT}.log" 2>&1 &
  SERVER_PID=$!
  ENDPOINTS="http://127.0.0.1:$SERVE_PORT"
  ready=0
  for ((attempt=0; attempt<360; attempt++)); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "Model server exited; see $RUN_DIR/serve-${SERVE_PORT}.log" >&2
      exit 1
    fi
    if curl -fsS --max-time 3 "$ENDPOINTS/model_info" > /dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 5
  done
  [[ "$ready" == 1 ]] || { echo 'Model server startup timed out' >&2; exit 1; }
fi

IFS=',' read -r -a BENCH_LIST <<< "$BENCHMARKS"
for policy in "${POLICIES[@]}"; do
  for benchmark in "${BENCH_LIST[@]}"; do
    "$PY" -u "$RUNNER" --benchmark "$benchmark" --policy "$policy" \
      --seed "$SEED" --endpoints "$ENDPOINTS" --concurrency "$CONCURRENCY" \
      --gateway-port "$GATEWAY_PORT" \
      2>&1 | tee -a "$RUN_DIR/${benchmark}_${policy}_s${SEED}.queue.log"
  done
done
