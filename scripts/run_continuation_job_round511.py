"""Use the new feedback adapter only for its registered candidate jobs."""
import sys
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R))
s=(R/'scripts/run_experiment_job_round509.py').read_text()
s=s.replace("s=s.replace(\"'scripts/experiment_gateway_round480.py'\",\"'scripts/experiment_gateway_round509.py'\")", "s=s.replace(\"'scripts/experiment_gateway_round480.py'\",\"'scripts/experiment_gateway_round511.py'\")")
assert 'experiment_gateway_round511.py' in s
exec(compile(s,str(R/'scripts/run_experiment_job_round509.py'),'exec'),{'__name__':'__main__','__file__':str(R/'scripts/run_experiment_job_round509.py')})
