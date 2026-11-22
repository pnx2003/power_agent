"""Run the native missing-only evaluation with the round489 candidate gateway."""
from pathlib import Path
import sys,json
ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT));j=json.loads(Path(sys.argv[sys.argv.index('--job')+1]).read_text());assert j['benchmark']=='automationbench' and j.get('anchor492')
s=(ROOT/'scripts/run_completion_job_round480.py').read_text().replace("'scripts/experiment_gateway_round480.py'","'scripts/automation_anchor_gateway_round492.py'");assert 'automation_anchor_gateway_round492' in s
exec(compile(s,str(ROOT/'scripts/run_completion_job_round480.py'),'exec'))
