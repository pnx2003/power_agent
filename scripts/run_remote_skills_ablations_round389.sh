#!/usr/bin/env bash
set -euo pipefail
cd /cpfs01/pnx/power_agent
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
exec artifacts/clawarena_team_env_round305/bin/python -u \
  scripts/queue_skills_resume_round389.py --role remote \
  --endpoint "${ENDPOINT:-http://127.0.0.1:18600}"
