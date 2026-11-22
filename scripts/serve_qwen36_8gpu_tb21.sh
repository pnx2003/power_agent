#!/usr/bin/env bash
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

exec /usr/local/bin/sglang serve \
  --model-path /cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B \
  --served-model-name Qwen/Qwen3.6-35B-A3B \
  --host 0.0.0.0 --port 8000 --tp-size 8 --dtype bfloat16 \
  --mem-fraction-static 0.72 --context-length 262144 \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  --enable-cache-report \
  --max-running-requests 16 --max-queued-requests 128
