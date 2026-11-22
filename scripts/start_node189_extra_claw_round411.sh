#!/usr/bin/env bash
set -euo pipefail
cd /cpfs01/pnx/power_agent
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
artifacts/clawarena_team_env_round305/bin/python - <<'PY'
import json,socket,subprocess,sys
from pathlib import Path
root=Path.cwd();directory=root/'artifacts/main_ablation_round404_20261027/node189'
status=json.loads((directory/'status.json').read_text())
if status['host']!=socket.gethostname():
    raise SystemExit('Please run this command on the189 experiment machine.')
with (directory/'extra_claw_supervisor_round411.log').open('a') as log:
    child=subprocess.Popen([sys.executable,'-u',str(root/'scripts/queue_node189_extra_claw_round411.py')],
        cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
print('Extra Claw queue PID:',child.pid)
print('Existing Skills jobs continue; total physical request cap stays12.')
print('Status:',directory/'extra_claw_round411.json')
PY
