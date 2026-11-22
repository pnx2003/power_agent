#!/usr/bin/env bash
set -euo pipefail

# Start this in the foreground after stopping the old server on the same port.
# Radix prefix caching is enabled by default; this flag only exposes hit counts
# as meta_info.cached_tokens so the agent/Harbor accounting can verify reuse.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
MODEL_PATH="${MODEL_PATH:-/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B}"
PORT="${PORT:-8000}"
TP_SIZE="${TP_SIZE:-4}"
exec /usr/local/bin/sglang serve \
  --model-path "$MODEL_PATH" \
  --served-model-name Qwen/Qwen3.6-35B-A3B \
  --host 0.0.0.0 --port "$PORT" --tp-size "$TP_SIZE" --dtype bfloat16 \
  --mem-fraction-static 0.80 --context-length 262144 \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  --enable-cache-report \
  --max-running-requests 24 --max-queued-requests 128
