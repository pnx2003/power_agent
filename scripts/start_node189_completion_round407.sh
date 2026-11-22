#!/usr/bin/env bash
set -euo pipefail
cd /cpfs01/pnx/power_agent
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
/cpfs01/pnx/power_agent/artifacts/clawarena_team_env_round305/bin/python - <<'PY'
import json,os,signal,socket,subprocess,time
from pathlib import Path
root=Path('/cpfs01/pnx/power_agent');directory=root/'artifacts/main_ablation_round404_20261027/node189'
directory.mkdir(exist_ok=True,parents=True)
# Replace only prior queue masters on this same machine. Benchmark children
# stay alive, and the new master adopts their original result directories.
for name in ['supervisor.json','status.json']:
 p=directory/name
 if not p.exists():continue
 state=json.loads(p.read_text());pid=state.get('pid')
 if not pid or state.get('host')!=socket.gethostname():continue
 try:
  argv=Path(f'/proc/{pid}/cmdline').read_bytes()
  if any(s in argv for s in [b'supervise_main_ablation_round407.py',b'queue_main_ablation_round404.py',b'queue_node189_mixed_round407.py']):os.kill(pid,signal.SIGTERM)
 except (FileNotFoundError,ProcessLookupError):pass
time.sleep(2)
with (directory/'supervisor.log').open('a') as log:
 child=subprocess.Popen(['/cpfs01/pnx/power_agent/artifacts/clawarena_team_env_round305/bin/python','-u',
  str(root/'scripts/queue_node189_mixed_round407.py'),'--supervise','--endpoint',os.environ.get('ENDPOINT','http://127.0.0.1:18600')],
  cwd=root,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
print('Node189 supervisor PID:',child.pid)
print('Status:',directory/'status.json')
print('Queue: SkillsBench 5 component ablations + Claw 4 component ablations; completed/owned groups skipped.')
PY
