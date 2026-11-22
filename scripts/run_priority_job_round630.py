"""Run a separately registered Claw development variant through official tools."""
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent')
source=(R/'scripts/run_priority_job_round593.py').read_text().replace('experiment_gateway_round593.py','experiment_gateway_round630.py')
exec(compile(source,str(R/'scripts/run_priority_job_round593.py'),'exec'),
     dict(__name__='__main__',__file__=str(R/'scripts/run_priority_job_round593.py')))
