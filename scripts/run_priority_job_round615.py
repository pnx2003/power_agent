"""Reuse official runners while installing the registered selective controller."""
from pathlib import Path
R = Path('/cpfs01/pnx/power_agent')
source = (R / 'scripts/run_priority_job_round593.py').read_text()
source = source.replace('experiment_gateway_round593.py', 'experiment_gateway_round615.py')
exec(compile(source, str(R / 'scripts/run_priority_job_round593.py'), 'exec'), dict(__name__='__main__', __file__=str(R / 'scripts/run_priority_job_round593.py')))
