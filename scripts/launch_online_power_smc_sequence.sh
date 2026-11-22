#!/usr/bin/env bash
set -euo pipefail
ROOT=/cpfs01/pnx/power_agent
OUT="$ROOT/artifacts/online_power_smc"
mkdir -p "$OUT"
session=power-agent-online-smc
tmux kill-session -t "$session" 2>/dev/null || true
tmux new-session -d -s "$session" "bash '$ROOT/scripts/run_online_power_smc_sequence.sh' > '$OUT/sequence.log' 2>&1"
pid=$(tmux display-message -p -t "$session" '#{pane_pid}')
printf '%s\n' "$pid" > "$OUT/sequence.pid"
printf '%s\n' "$session" > "$OUT/sequence.tmux_session"
printf 'started tmux=%s pid=%s log=%s\n' "$session" "$pid" "$OUT/sequence.log"
