import json,os,time,runpy
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');R=ROOT/'artifacts/qwen35_resume_round482_20261102'
for j in json.loads((R/'registration.json').read_text())['jobs']:
 state=Path(j['folder'])/'resume482_supervisor.json'
 if state.exists():
  data=json.loads(state.read_text())
  if data.get('exit_code') is None:
   try:os.kill(data['supervisor_pid'],15)
   except ProcessLookupError:pass
# Supervisors reap their own process trees before releasing the coordinator locks.
for _ in range(60):
 live=False
 for j in json.loads((R/'registration.json').read_text())['jobs']:
  state=Path(j['folder'])/'resume482_supervisor.json'
  if not state.exists():continue
  p=Path('/proc')/str(json.loads(state.read_text())['supervisor_pid'])/'stat'
  try:live|=not p.read_text().split(') ')[1].startswith('Z')
  except FileNotFoundError:pass
 if not live:break
 time.sleep(.3)
runpy.run_path(str(ROOT/'scripts/launch_qwen35_resume_round482.py'),run_name='__main__')
