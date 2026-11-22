#!/usr/bin/env bash
set -euo pipefail

cd /cpfs01/pnx/power_agent
set -a
source /cpfs01/pnx/terminal-bench-2-1/pnx/.env
set +a

export NO_PROXY="${NO_PROXY:-${no_proxy:-}},127.0.0.1,localhost,agentbay.cn-hangzhou.aliyuncs.com"
export no_proxy="$NO_PROXY"
export PYTHONPATH="/cpfs01/pnx/power_agent:/cpfs01/pnx/terminal-bench-2-1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export LITELLM_LOCAL_MODEL_COST_MAP=True

cfg=$(mktemp /tmp/tb21-v21-gpu45-XXXXXX.json)
trap 'rm -f "$cfg"' EXIT

python - "$cfg" <<'PY'
import json, sys
src = json.load(open('configs/artifact_mcmc_v20_affected.json'))
excluded = {
    'bn-fit-modify', 'caffe-cifar-10', 'feal-linear-cryptanalysis',
    'fix-ocaml-gc', 'pytorch-model-cli', 'mteb-leaderboard',
}
src['job_name'] = 'artifact-mcmc-power-v21-token-block-gpu45-20260911'
src['n_concurrent_trials'] = 12
src['agents'][0]['kwargs']['api_base'] = 'http://127.0.0.1:8001/v1'
src['datasets'][0]['task_names'] = [
    t for t in src['datasets'][0]['task_names'] if t not in excluded
]
json.dump(src, open(sys.argv[1], 'w'), indent=2)
PY

curl --noproxy '*' --fail --silent --show-error --max-time 10 \
  http://127.0.0.1:8001/v1/models >/dev/null

exec /cpfs01/pnx/miniconda3/envs/tb2.1/bin/harbor job start \
  --config "$cfg" --n-concurrent 12 --n-concurrent-agents 12
