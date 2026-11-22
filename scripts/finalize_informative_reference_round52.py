import json,subprocess,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent')
while True:
 p=ROOT/'artifacts/informative_reference_owned_queue_round52_20261013.json'
 if p.exists():
  phase=json.loads(p.read_text())['phase']
  if phase.startswith('terminal_fixed')or phase=='qualification_failed_preserve_unlaunched':
   subprocess.run(['python','-m','scripts.analyze_informative_reference_round50','--round','52'],cwd=ROOT,check=True)
   break
 time.sleep(15)
