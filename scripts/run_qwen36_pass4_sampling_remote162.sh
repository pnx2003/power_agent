#!/usr/bin/env bash
set -uo pipefail

# Qwen3.6 matched sampling arm. The remote endpoint may be restarted
# independently, so wait for /v1/models instead of submitting a guaranteed
# connection-refused Harbor job. Set REMOTE_HOST to reuse this runner on a
# different Qwen3.6 server.
ROOT=/cpfs01/pnx/power_agent
BENCH=/cpfs01/pnx/terminal-bench-2-1
PY=/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python
REMOTE_HOST=${REMOTE_HOST:-109.22.128.162}
REMOTE_LABEL=${REMOTE_LABEL:-remote${REMOTE_HOST##*.}}
ENDPOINT="http://${REMOTE_HOST}:18600/v1"
MODEL=Qwen/Qwen3.6-35B-A3B
TOKENIZER=/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
JOB_PREFIX=${JOB_PREFIX:-tb21-pass4-dev-phase-feedback-qwen36}
JOB="${JOB_PREFIX}-${REMOTE_LABEL}-${STAMP}"
LOGDIR="$ROOT/artifacts/pass4_sampling_qwen36_${REMOTE_LABEL}/$STAMP"
mkdir -p "$LOGDIR"
CONCURRENCY=${CONCURRENCY:-4}
TASKS_CSV=${TASKS_CSV:-constraints-scheduling,raman-fitting,bn-fit-modify,crack-7z-hash,tune-mjcf,dna-insert,protein-assembly,video-processing}
FULL2_ALL=${FULL2_ALL:-0}
EXCLUDE_CSV=${EXCLUDE_CSV:-}

IFS=',' read -r -a TASKS <<< "$TASKS_CSV"
IFS=',' read -r -a EXCLUDED_TASKS <<< "$EXCLUDE_CSV"

set -a
source "$BENCH/pnx/.env"
set +a
export PYTHONPATH="$BENCH/terminus_self_evolve/upstream/harbor-0.18.0/package:$BENCH:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"

echo "[$(date -u +%FT%TZ)] waiting for $ENDPOINT (job=$JOB)" | tee "$LOGDIR/runner.log"
until env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
  curl -fsS --max-time 10 "$ENDPOINT/models" >"$LOGDIR/models.json" 2>"$LOGDIR/models.error"; do
  echo "[$(date -u +%FT%TZ)] endpoint unavailable; retrying in 30s" | tee -a "$LOGDIR/runner.log"
  sleep 30
done
grep -q 'Qwen/Qwen3.6-35B-A3B' "$LOGDIR/models.json" || {
  echo "[$(date -u +%FT%TZ)] endpoint model mismatch:" | tee -a "$LOGDIR/runner.log"
  cat "$LOGDIR/models.json" | tee -a "$LOGDIR/runner.log"
  exit 2
}

echo "[$(date -u +%FT%TZ)] endpoint ready; using stock-SGLang T=1 base rescoring (concurrency=$CONCURRENCY full2_all=$FULL2_ALL excluded=${#EXCLUDED_TASKS[@]})" | tee -a "$LOGDIR/runner.log"
TASK_ARGS=()
if [[ "$FULL2_ALL" == 1 ]]; then
  TASK_ARGS+=(--full2-tasks --unlimited-turns)
else
  for task in "${TASKS[@]}"; do
    TASK_ARGS+=(--task "$task")
  done
fi
for task in "${EXCLUDED_TASKS[@]}"; do
  [[ -n "$task" ]] && TASK_ARGS+=(--exclude-task "$task")
done

env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
  -u ALL_PROXY -u all_proxy "$PY" scripts/run_baseline.py \
  --config configs/online_power_smc.yaml \
  --job-name "$JOB" \
  --api-base "$ENDPOINT" \
  --model-name "openai/$MODEL" \
  --tokenizer-path "$TOKENIZER" \
  --attempts 1 \
  --concurrency "$CONCURRENCY" \
  --particles 3 \
  --horizon 4 \
  --proposal-temperature 0.6 \
  --mode fixed_power_smc \
  --fixed-alpha 2.0 \
  --weight-mode phase_feedback \
  --reasoning-alpha 1.0 \
  --action-alpha 1.2 \
  --feedback-beta 1.0986122886681098 \
  "${TASK_ARGS[@]}" \
  >"$LOGDIR/harbor.log" 2>&1
rc=$?
echo "[$(date -u +%FT%TZ)] Harbor exited rc=$rc" | tee -a "$LOGDIR/runner.log"
exit "$rc"
