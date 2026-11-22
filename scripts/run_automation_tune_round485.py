"""Use the official missing-only runner with a separate candidate gateway."""
from pathlib import Path
import sys,json
ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT))
spec=Path(sys.argv[sys.argv.index('--job')+1]);job=json.loads(spec.read_text())
assert job['benchmark']=='automationbench' and job.get('automation485')
source=(ROOT/'scripts/run_completion_job_round480.py').read_text().replace("'scripts/experiment_gateway_round480.py'","'scripts/automation_tune_gateway_round485.py'")
assert 'automation_tune_gateway_round485' in source
exec(compile(source,str(ROOT/'scripts/run_completion_job_round480.py'),'exec'))
