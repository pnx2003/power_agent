#!/usr/bin/env bash
set -euo pipefail
cd /cpfs01/pnx/power_agent
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
queue_directory=artifacts/skills_tuning_round416_20261029/189
mkdir -p "$queue_directory"
nohup setsid artifacts/clawarena_team_env_round305/bin/python -u \
    scripts/queue_skills_tuning_round416.py --role 189 \
    >"$queue_directory/queue.log" 2>&1 </dev/null &
printf 'Node189 SkillsBench queue controller PID: %s\n' "$!"
printf 'Reuses persistent Qwen serving; waits for prior experiments AND queued ablations; ignores resident GPU serving.\n'
printf 'Status: %s/status.json\n' "$queue_directory"
