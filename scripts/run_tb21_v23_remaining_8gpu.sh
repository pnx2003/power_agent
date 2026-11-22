#!/usr/bin/env bash
set -euo pipefail
cd /cpfs01/pnx/power_agent
set -a
source /cpfs01/pnx/terminal-bench-2-1/pnx/.env
set +a
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SGLANG_RETURN_ORIGINAL_LOGPROB=0
export NO_PROXY="${NO_PROXY:-${no_proxy:-}},127.0.0.1,localhost,agentbay.cn-hangzhou.aliyuncs.com"
export no_proxy="$NO_PROXY"
export PYTHONPATH="/cpfs01/pnx/power_agent:/cpfs01/pnx/terminal-bench-2-1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export LITELLM_LOCAL_MODEL_COST_MAP=True

base_config="configs/artifact_mcmc_v20_affected.json"
config=$(mktemp /tmp/tb21-v23-remaining-XXXXXX.json)
python - "$base_config" "$config" <<'PY'
import glob, json, os, sys
src = json.load(open(sys.argv[1]))
all_tasks = sorted(name for name in os.listdir('/cpfs01/pnx/terminal-bench-2-1/tasks')
                   if os.path.isdir('/cpfs01/pnx/terminal-bench-2-1/tasks/' + name))
def scored(pattern):
    out = set()
    for p in glob.glob(pattern, recursive=True):
        try:
            float(open(p).read().strip())
        except (OSError, ValueError):
            continue
        out.add(os.path.basename(os.path.dirname(os.path.dirname(p))).split('__')[0])
    return out
v22 = scored('/cpfs01/pnx/power_agent/jobs/artifact-mcmc-power-v22-trajectory-*/**/verifier/reward.txt')
full2 = scored('/cpfs01/pnx/terminal-bench-2-1/jobs/tb-2-1-qwen-full2/**/reward.txt')
common_scored = v22 & full2
remaining = [name for name in all_tasks if name not in common_scored]
assert len(all_tasks) == 89, len(all_tasks)
assert len(common_scored) == 32, len(common_scored)
assert len(remaining) == 57, len(remaining)
src['job_name'] = 'artifact-mcmc-power-v23-remaining-8gpu-20260912'
src['n_concurrent_trials'] = 24
src['datasets'][0]['task_names'] = remaining
src['agents'][0]['kwargs']['api_base'] = 'http://127.0.0.1:8000/v1'
src['agents'][0]['kwargs']['block_size'] = 4
src['agents'][0]['kwargs']['token_block_mode'] = False
src['agents'][0]['kwargs']['trajectory_score_mode'] = 'turn_mean'
src['agents'][0]['kwargs']['length_normalize_scores'] = False
json.dump(src, open(sys.argv[2], 'w'), indent=2)
print(f'common_scored={len(common_scored)} remaining_tasks={len(remaining)}')
PY

for pid in $(pgrep -f 'sglang serve.*--port 8000' || true) $(pgrep -f 'sglang serve.*--port 8001' || true); do
  kill "$pid" 2>/dev/null || true
done
for _ in $(seq 1 60); do
  if ! pgrep -f 'sglang serve.*--port 800[01]' >/dev/null; then break; fi
  sleep 1
done

nohup /usr/bin/python3 /usr/local/bin/sglang serve \
  --model-path /cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B \
  --served-model-name Qwen/Qwen3.6-35B-A3B \
  --host 0.0.0.0 --port 8000 --tp-size 8 --dtype bfloat16 \
  --mem-fraction-static 0.80 --context-length 262144 \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  --max-running-requests 48 --max-queued-requests 256 \
  > jobs/artifact-mcmc-power-v23-remaining-8gpu-20260912.sglang.log 2>&1 &

for _ in $(seq 1 300); do
  if curl --noproxy '*' --fail --silent --show-error --max-time 5 \
      http://127.0.0.1:8000/v1/models >/dev/null; then
    break
  fi
  sleep 2
done
curl --noproxy '*' --fail --silent --show-error --max-time 10 \
  http://127.0.0.1:8000/v1/models >/dev/null

exec env AGENTBAY_API_KEY="$AGENTBAY_API_KEY" OPENAI_API_KEY="$OPENAI_API_KEY" \
  /cpfs01/pnx/miniconda3/envs/tb2.1/bin/harbor job start \
  --config "$config" --n-concurrent 24 --n-concurrent-agents 24
