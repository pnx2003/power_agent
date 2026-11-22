import json,subprocess,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent')
while True:
 p=ROOT/'artifacts/action_prefill_owned_queue_round56_20261013.json'
 if p.exists():
  phase=json.loads(p.read_text())['phase']
  if phase.startswith('terminal_fixed')or phase=='qualification_failed_preserve_unlaunched':
   subprocess.run(['python','-m','scripts.analyze_action_prefill_round56','--round','56'],cwd=ROOT,check=True)
   break
 time.sleep(15)
