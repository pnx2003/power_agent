#!/usr/bin/env bash
set -euo pipefail
cd /cpfs01/pnx/power_agent
exec bash scripts/run_cumulative_mcmc.sh configs/artifact_mcmc_v15_mh2_full.json
