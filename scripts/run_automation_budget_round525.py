"""One missing-only chunk with an explicit, recorded evaluation budget."""
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent')
s=(R/'scripts/run_experiment_job_round509.py').read_text()
s=s.replace("'scripts/experiment_gateway_round509.py'", "'scripts/automation_budget_gateway_round525.py'")
needle="  exec(compile(s,str(R/'scripts/run_completion_job_round480.py'),'exec'),"
patch="""  s=s.replace("'--max-steps','50'", "'--max-steps',str(job.get('max_steps',50))")
  s=s.replace('for attempt in range(first,first+3):', 'for attempt in range(first,first+1):')
  s=s.replace('tasks=pending[:1] if', "tasks=pending[:int(job.get('dispatch_chunk',12))] if job.get('dispatch_chunk') else pending[:1] if")
  s=s.replace('if not pending:break', "if not pending or time.time()>=job.get('deadline_epoch',float('inf')):break")
"""
assert needle in s
s=s.replace(needle,patch+needle)
exec(compile(s,str(R/'scripts/run_experiment_job_round509.py'),'exec'),{'__name__':'__main__','__file__':str(R/'scripts/run_experiment_job_round509.py')})
