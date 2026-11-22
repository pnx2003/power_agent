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

base_config="configs/artifact_mcmc_v20_affected.json"
config_a=$(mktemp /tmp/tb21-v22-gpu03-XXXXXX.json)
config_b=$(mktemp /tmp/tb21-v22-gpu47-XXXXXX.json)

python - "$base_config" "$config_a" "$config_b" <<'PY'
import json, sys
src = json.load(open(sys.argv[1]))
tasks = list(src['datasets'][0]['task_names'])
mid = (len(tasks) + 1) // 2

for out, name, port, subset in [
    (sys.argv[2], 'artifact-mcmc-power-v22-trajectory-gpu03-20260911', 8000, tasks[:mid]),
    (sys.argv[3], 'artifact-mcmc-power-v22-trajectory-gpu47-20260911', 8001, tasks[mid:]),
]:
    cfg = json.loads(json.dumps(src))
    cfg['job_name'] = name
    cfg['n_concurrent_trials'] = 12
    cfg['datasets'][0]['task_names'] = subset
    cfg['agents'][0]['kwargs']['api_base'] = f'http://127.0.0.1:{port}/v1'
    cfg['agents'][0]['kwargs']['block_size'] = 4
    cfg['agents'][0]['kwargs']['token_block_mode'] = False
    cfg['agents'][0]['kwargs']['trajectory_score_mode'] = 'turn_mean'
    cfg['agents'][0]['kwargs']['length_normalize_scores'] = False
    json.dump(cfg, open(out, 'w'), indent=2)
PY

curl --noproxy '*' --fail --silent --show-error --max-time 10 http://127.0.0.1:8000/v1/models >/dev/null
curl --noproxy '*' --fail --silent --show-error --max-time 10 http://127.0.0.1:8001/v1/models >/dev/null

nohup env AGENTBAY_API_KEY="$AGENTBAY_API_KEY" OPENAI_API_KEY="$OPENAI_API_KEY" /cpfs01/pnx/miniconda3/envs/tb2.1/bin/harbor job start \
  --config "$config_a" --n-concurrent 12 --n-concurrent-agents 12 \
  > jobs/artifact-mcmc-power-v22-trajectory-gpu03-20260911.log 2>&1 &
pid_a=$!
nohup env AGENTBAY_API_KEY="$AGENTBAY_API_KEY" OPENAI_API_KEY="$OPENAI_API_KEY" /cpfs01/pnx/miniconda3/envs/tb2.1/bin/harbor job start \
  --config "$config_b" --n-concurrent 12 --n-concurrent-agents 12 \
  > jobs/artifact-mcmc-power-v22-trajectory-gpu47-20260911.log 2>&1 &
pid_b=$!

echo "gpu03_pid=$pid_a"
echo "gpu47_pid=$pid_b"
echo "gpu03_config=$config_a"
echo "gpu47_config=$config_b"
