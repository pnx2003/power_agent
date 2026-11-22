#!/usr/bin/env bash
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export SGLANG_RETURN_ORIGINAL_LOGPROB=0
export SGLANG_DISABLE_CUDNN_CHECK=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="/cpfs01/pnx/power_agent/scripts/qwen35_sglang_compat${PYTHONPATH:+:$PYTHONPATH}"
SGLANG_PYTHON="${SGLANG_PYTHON:-/usr/bin/python3}"
MAMBA_ARGS=()
if [[ "${MAMBA_SCHEDULER_STRATEGY:-no_buffer}" == "extra_buffer" ]]; then
  MAMBA_ARGS=(--mamba-scheduler-strategy extra_buffer \
    --mamba-track-interval "${MAMBA_TRACK_INTERVAL:-256}")
fi

exec "$SGLANG_PYTHON" /usr/local/bin/sglang serve \
  --model-path /cpfs01/models/Qwen/Qwen3.5-35B-A3B \
  --served-model-name Qwen/Qwen3.5-35B-A3B \
  --host 0.0.0.0 --port "${MODEL_PORT:-8000}" \
  --tp-size 8 --dtype bfloat16 \
  --mem-fraction-static "${MODEL_MEM_FRACTION:-0.72}" --context-length 262144 \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  --enable-cache-report \
  --max-running-requests 16 --max-queued-requests 128 \
  "${MAMBA_ARGS[@]}"
