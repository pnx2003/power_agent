#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export SGLANG_RETURN_ORIGINAL_LOGPROB=0
export PYTHONUNBUFFERED=1
exec /usr/bin/python3 /usr/local/bin/sglang serve \
  --model-path /cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B \
  --served-model-name Qwen/Qwen3.6-35B-A3B \
  --host 0.0.0.0 --port "${MODEL_PORT:-8000}" \
  --tp-size "${MODEL_TP_SIZE:-4}" --dtype bfloat16 \
  --mem-fraction-static 0.80 --context-length 262144 \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  --max-running-requests 24 --max-queued-requests 128
