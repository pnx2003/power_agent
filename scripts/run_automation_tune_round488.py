"""Official missing-only Automation runner for round488 candidates."""
from pathlib import Path
import sys,json
ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT));job=json.loads(Path(sys.argv[sys.argv.index('--job')+1]).read_text());assert job['benchmark']=='automationbench' and job.get('automation488')
s=(ROOT/'scripts/run_completion_job_round480.py').read_text().replace("'scripts/experiment_gateway_round480.py'","'scripts/automation_tune_gateway_round488.py'");assert 'automation_tune_gateway_round488' in s
exec(compile(s,str(ROOT/'scripts/run_completion_job_round480.py'),'exec'))
