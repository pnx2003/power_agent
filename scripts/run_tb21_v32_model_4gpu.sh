#!/usr/bin/env bash
set -euo pipefail
cd /cpfs01/pnx/power_agent

export CUDA_VISIBLE_DEVICES=0,1,2,3
export MODEL_TP_SIZE=4
export MODEL_PORT=8000
export SGLANG_RETURN_ORIGINAL_LOGPROB=0

exec bash scripts/run_tb21_qwen_local.sh
