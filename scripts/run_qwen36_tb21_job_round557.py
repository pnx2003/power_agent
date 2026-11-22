"""Use the registered runner with readiness supplied by the model watcher."""
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent')
s=(R/'scripts/run_experiment_job_round509.py').read_text()
needle="runner.ready_states=lambda:j['endpoints']"
assert s.count(needle)==1
s=s.replace(needle,"runner.ready_states=lambda:json.loads(Path(j['ready_backends_file557']).read_text()).get('ready',[])")
exec(compile(s,str(R/'scripts/run_experiment_job_round509.py'),'exec'),globals())
