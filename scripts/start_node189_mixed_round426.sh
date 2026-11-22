#!/usr/bin/env bash
set -euo pipefail
cd /cpfs01/pnx/power_agent
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
queue_directory=artifacts/node189_mixed_round426_20261030
mkdir -p "$queue_directory"
artifacts/clawarena_team_env_round305/bin/python - <<'PY'
from scripts.queue_node189_mixed_round426 import check_host, prepare
check_host()
prepare()
PY
nohup setsid artifacts/clawarena_team_env_round305/bin/python -u \
    scripts/queue_node189_mixed_round426.py --guard \
    >>"$queue_directory/queue.log" 2>&1 </dev/null &
printf 'Node189 mixed queue guard PID: %s\n' "$!"
printf 'Existing SkillsBench and model service keep running; shared model request cap: 12.\n'
printf 'Status: %s/status.json\n' "$queue_directory"
