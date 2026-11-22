#!/usr/bin/env bash
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/cpfs01/pnx/power_agent${PYTHONPATH:+:$PYTHONPATH}"
python3 -u - <<'PY'
import json,time
from pathlib import Path
gate=Path('/cpfs01/pnx/power_agent/artifacts/remote147_replacement_boot_allowed_round134_20261016.json')
print('Waiting for the previous service to finish its registered work.',flush=True)
while not (gate.exists() and json.loads(gate.read_text()).get('old_job_stopped')):
    time.sleep(5)
PY
python3 /cpfs01/pnx/power_agent/scripts/patch_sglang_prefill_none_round133.py /sgl-workspace/sglang/python/sglang/srt/layers/utils/logprob.py
exec python3 -m sglang.launch_server --model-path /cpfs01/models/Qwen/Qwen3.5-35B-A3B --served-model-name Qwen/Qwen3.5-35B-A3B --host 0.0.0.0 --port 18600 --tp-size 8 --dtype bfloat16 --mem-fraction-static 0.68 --context-length 262144 --reasoning-parser qwen3 --tool-call-parser qwen3_coder --max-running-requests 12 --max-queued-requests 256 --chunked-prefill-size 4096 --max-prefill-tokens 4096 --enable-custom-logit-processor
