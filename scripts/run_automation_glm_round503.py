"""Run the native missing-only evaluation with the round489 candidate gateway."""
from pathlib import Path
import sys,json
ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT));j=json.loads(Path(sys.argv[sys.argv.index('--job')+1]).read_text());assert j['benchmark']=='automationbench' and j.get('tuning503')
s=(ROOT/'scripts/run_completion_job_round480.py').read_text().replace("'scripts/experiment_gateway_round480.py'","'scripts/automation_glm_gateway_round503.py'");assert 'automation_glm_gateway_round503' in s
s=s.replace("job['policy'] in ['sentry_author','gwa_author','sentinel_author'] and not selected","(job.get('technical_smoke') or job['policy'] in ['sentry_author','gwa_author','sentinel_author']) and not selected")
exec(compile(s,str(ROOT/'scripts/run_completion_job_round480.py'),'exec'))
