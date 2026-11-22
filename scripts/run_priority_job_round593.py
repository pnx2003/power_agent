"""Run official benchmark harnesses with the frozen evidence gateway."""
import json
import sys
import time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(R))
job=json.loads(Path(sys.argv[sys.argv.index('--job')+1]).read_text())
pause612=Path(job['folder'])/'pause_experiment612.json'
while pause612.exists():
    time.sleep(30)
runner='run_paper_gap_job_round579.py' if job['benchmark']=='clawarena_audio' else 'run_experiment_job_round509.py'
source=(R/'scripts'/runner).read_text()
for name in ('experiment_gateway_round509.py','experiment_gateway_round579.py'):
    source=source.replace(name,'experiment_gateway_round593.py')
exec(compile(source,str(R/'scripts'/runner),'exec'),dict(__name__='__main__',__file__=str(R/'scripts'/runner)))
