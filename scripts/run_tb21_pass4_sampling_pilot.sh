#!/usr/bin/env bash
set -uo pipefail

# Matched development pilot for the pass@4 design.  The base arm is four
# independent full trajectories.  The three online arms use three persistent
# AgentBay particles and a four-turn horizon; they are deliberately run after
# the base arm so the local Qwen server is not flooded by all arms at once.

ROOT=/cpfs01/pnx/power_agent
BENCH=/cpfs01/pnx/terminal-bench-2-1
PY=/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python
TASKS=(
  constraints-scheduling
  raman-fitting
  bn-fit-modify
  crack-7z-hash
  tune-mjcf
  dna-insert
  protein-assembly
  video-processing
)
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOGDIR="$ROOT/artifacts/pass4_sampling_pilot/$STAMP"
mkdir -p "$LOGDIR"

set -a
source "$BENCH/pnx/.env"
set +a
# The benchmark env file defines PYTHONPATH itself.  Append the repository
# after sourcing it so run_tb21_qwen35_full can import the local scripts
# package instead of failing before Harbor is submitted.
export PYTHONPATH="$BENCH/terminus_self_evolve/upstream/harbor-0.18.0/package:$BENCH:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"

BASE_TASK_ARGS=(--task-names "${TASKS[@]}")
ONLINE_TASK_ARGS=()
for task in "${TASKS[@]}"; do
  ONLINE_TASK_ARGS+=(--task "$task")
done
run_logged() {
  local label=$1
  shift
  echo "[$(date -u +%FT%TZ)] START $label" | tee -a "$LOGDIR/sequence.log"
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
    -u ALL_PROXY -u all_proxy "$@" >"$LOGDIR/$label.log" 2>&1
  local rc=$?
  echo "[$(date -u +%FT%TZ)] END $label rc=$rc" | tee -a "$LOGDIR/sequence.log"
  return "$rc"
}

base_job="tb21-pass4-dev-base-qwen35-$STAMP"
run_logged "$base_job" "$PY" scripts/run_tb21_qwen35_full.py \
  --arm base --job-name "$base_job" --attempts 4 --concurrency 2 \
  --credential-env-file "$BENCH/pnx/.env" "${BASE_TASK_ARGS[@]}" || true

run_online() {
  local label=$1
  shift
  run_logged "$label" "$PY" scripts/run_baseline.py \
    --config configs/online_power_smc.yaml --job-name "$label" \
    --api-base http://127.0.0.1:8000/v1 --model-name openai/Qwen/Qwen3.5-35B-A3B \
    --tokenizer-path /cpfs01/models/Qwen/Qwen3.5-35B-A3B \
    --attempts 1 --concurrency 2 --particles 3 --horizon 4 \
    --proposal-temperature 0.6 "${ONLINE_TASK_ARGS[@]}" "$@" || true
}

run_online "tb21-pass4-dev-iid3-qwen35-$STAMP" \
  --mode iid_rollout --weight-mode whole_power
run_online "tb21-pass4-dev-power3-qwen35-$STAMP" \
  --mode fixed_power_smc --fixed-alpha 2.0 --weight-mode whole_power
run_online "tb21-pass4-dev-phase3-qwen35-$STAMP" \
  --mode fixed_power_smc --weight-mode phase_power \
  --reasoning-alpha 1.0 --action-alpha 1.2 --feedback-beta 0.0
run_online "tb21-pass4-dev-phase-feedback3-qwen35-$STAMP" \
  --mode fixed_power_smc --weight-mode phase_feedback \
  --reasoning-alpha 1.0 --action-alpha 1.2 --feedback-beta 1.0986122886681098

date -u +%FT%TZ > "$LOGDIR/finished_at"
