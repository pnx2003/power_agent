from pathlib import Path
import json,sys
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R));j=json.loads(Path(sys.argv[sys.argv.index('--job')+1]).read_text());assert j.get('repeat507')
s=(R/'scripts/run_completion_job_round480.py').read_text().replace("'scripts/experiment_gateway_round480.py'","'scripts/sentry_repeat_gateway_round507.py'");exec(compile(s,str(R/'scripts/run_completion_job_round480.py'),'exec'))
