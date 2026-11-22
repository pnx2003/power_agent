"""Use the existing official task runner with the capped tuning gateway."""
import json
import os
import sys
from pathlib import Path

R = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(R))
job = json.loads(Path(sys.argv[sys.argv.index('--job')+1]).read_text())
stop_file = Path(job['folder'])/'queue_stop.json'
if stop_file.exists():
    print('Job admission stopped:', stop_file, flush=True)
    raise SystemExit(0)
campaign = R/'artifacts/qwen36_automation_tuning_round567_20261110/full_roster_override571.json'
if campaign.exists() and not job.get('full_roster571') and Path(job['folder']).name != 'pilot':
    Path(job['folder']).joinpath('delegated_to_full571.json').write_text(campaign.read_text())
    raise SystemExit(0)
for key in list(os.environ):
    if key.lower() in ('http_proxy', 'https_proxy', 'all_proxy'):
        os.environ.pop(key)
os.environ['SKILLSBENCH_SERVED_MODEL'] = job['served_model']
source = (R/'scripts/run_completion_job_round480.py').read_text()
source = source.replace("'scripts/experiment_gateway_round480.py'",
                        "'scripts/automation_gateway_round567.py'")
exec(compile(source, str(R/'scripts/run_completion_job_round480.py'), 'exec'),
     dict(__name__='__main__', __file__=str(R/'scripts/run_completion_job_round480.py')))
