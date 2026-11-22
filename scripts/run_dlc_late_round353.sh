#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
cd /cpfs01/pnx/power_agent
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

pack_id="${1:?Usage: bash scripts/run_dlc_late_round353.sh seed111_part01}"
export_dir="${DLC_EXPORT_DIR:-/cpfs01/pnx/power_agent/artifacts/research_supplement_round326_20261021/dlc_late_round353}"
manifest="$export_dir/manifests/$pack_id.json"
run_dir="$export_dir/runs/$pack_id"
eval_python="${EVAL_PYTHON:-/cpfs01/pnx/power_agent/artifacts/clawarena_team_env_round305/bin/python}"
serve_python="${SERVE_PYTHON:-python}"
model_port="${MODEL_PORT:-18600}"
gateway_port="${GATEWAY_PORT:-18753}"
mkdir -p "$run_dir"
exec 9>"$run_dir/launcher.lock"
flock -n 9
exec 8>"/tmp/power_agent_dlc_model_${model_port}.lock"
flock -n 8
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "Pack=$pack_id model_endpoint=0.0.0.0:$model_port logs=$run_dir"
# This foreground supervisor deliberately remains alive after evaluation exits.
# It uses the serving Python, so missing evaluation dependencies cannot kill serving.
exec "$serve_python" -u scripts/dlc_service_supervisor_round354.py \
  --pack "$manifest" --run-dir "$run_dir" \
  --serve-python "$serve_python" --eval-python "$eval_python" \
  --model-port "$model_port" --gateway-port "$gateway_port" \
  --admission-hours "${ADMISSION_HOURS:-22}"
