#!/usr/bin/env bash
set -euo pipefail
# Prepared only. Inspect the failed server log and GPU state before execution on147.
# Auxiliary logit-feature collection remains stopped.
exec /usr/bin/python3 -m sglang.launch_server --model-path /cpfs01/models/Qwen/Qwen3.5-35B-A3B --served-model-name Qwen/Qwen3.5-35B-A3B --host 0.0.0.0 --port 18600 --tp-size 8 --dtype bfloat16 --context-length 262144 --mem-fraction-static 0.68 --max-running-requests 12 --max-queued-requests 256 --chunked-prefill-size 4096 --reasoning-parser qwen3 --tool-call-parser qwen3_coder
