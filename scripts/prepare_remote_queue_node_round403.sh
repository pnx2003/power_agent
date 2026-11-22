#!/usr/bin/env bash
set -euo pipefail
queue_node="${1:?Usage: bash scripts/prepare_remote_queue_node_round403.sh 145|147|160}"
case "$queue_node" in 145|147|160) ;; *) exit 2 ;; esac
cd /cpfs01/pnx/power_agent
queue_python=/tmp/power-agent-paper-env401/bin/python
queue_directory="artifacts/remote_queue_handoff_round403_20261027/$queue_node"
mkdir -p "$queue_directory"
if ! "$queue_python" -c 'import torch,chromadb,sklearn,tavily,dotenv,rouge_score; from transformers import AutoModel' >/dev/null 2>&1; then
    python3 -m venv --system-site-packages /tmp/power-agent-paper-env401
    "$queue_python" -m pip install 'transformers==5.2.0' chromadb scikit-learn tavily-python python-dotenv rouge-score fastapi uvicorn httpx websocket-client jinja2 pyyaml
fi
nohup setsid "$queue_python" scripts/remote_queue_node_round403.py --node "$queue_node" \
    >"$queue_directory/worker.log" 2>&1 </dev/null &
printf 'Remote preparation worker PID: %s; readiness: %s/ready.json\n' "$!" "$queue_directory"
printf 'This prepares the node; it does not stop or migrate the current local queues.\n'
