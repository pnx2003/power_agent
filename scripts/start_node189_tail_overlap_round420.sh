#!/usr/bin/env bash
set -euo pipefail
cd /cpfs01/pnx/power_agent
artifacts/clawarena_team_env_round305/bin/python - <<'PY'
from pathlib import Path
import json,os,signal,socket,time
root=Path.cwd()
status=root/'artifacts/main_ablation_round404_20261027/node189/status.json'
expected=json.loads(status.read_text()).get('host')
if expected and socket.gethostname()!=expected:raise SystemExit('Please run this script on node189 itself.')
flag=root/'artifacts/skills_tuning_round416_20261029/189/allow_tail_overlap.json'
flag.parent.mkdir(parents=True,exist_ok=True)
flag.write_text(json.dumps(dict(enabled=True,max_remaining_tasks=1,at=time.time(),reason='Allow the single existing environment tail to continue alongside new exploration; shared request cap12.'),indent=2))
for proc in Path('/proc').glob('[0-9]*/cmdline'):
    try:args=proc.read_bytes().split(b'\0')
    except OSError:continue
    if any(a.endswith(b'/queue_skills_tuning_round416.py') for a in args) and b'--role' in args and args[args.index(b'--role')+1]==b'189':
        try:os.kill(int(proc.parent.name),signal.SIGTERM)
        except ProcessLookupError:pass
print('Single old environment tail may overlap. Existing experiment and GPU serving processes remain running.')
PY
bash scripts/start_node189_skills_tuning_round416.sh
