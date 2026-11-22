import json,subprocess,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent')
while True:
 p=ROOT/'artifacts/action_prefill_owned_queue_round57_20261013.json'
 if p.exists():
  phase=json.loads(p.read_text())['phase']
  if phase.startswith('terminal_fixed')or phase=='qualification_failed_preserve_unlaunched':
   subprocess.run(['python','-m','scripts.analyze_action_prefill_round56','--round','57'],cwd=ROOT,check=True)
   break
 c=ROOT/'artifacts/action_prefill_confirmation_coordinator_round57_20261013.json'
 if c.exists()and json.loads(c.read_text()).get('phase')in ['pilot_not_qualified_no_confirmation','mechanical_or_teacher_exposure_failure_no_confirmation']:
  break
 time.sleep(15)
