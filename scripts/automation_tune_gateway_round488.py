"""AutomationBench-only model-specific candidates on existing admission slots."""
import json,os
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');job=json.loads(Path(os.environ['RESEARCH_JOB_FILE']).read_text())
assert job['evaluation_benchmark']=='automationbench' and job.get('automation488')
source=(ROOT/'scripts/experiment_gateway_round480.py').read_text()
old="from power_agent.automationbench_feedback_round468 import Adapter\n host.progress_adapter=Adapter(JOB['automation468'])"
new="from power_agent.automationbench_feedback_round488 import Adapter\n host.progress_adapter=Adapter(JOB['automation488'])"
assert old in source;source=source.replace(old,new).replace('core,transport=host.core,host.transport',"core,transport=host.core,host.transport\nhost.names={name:i+1 for i,name in enumerate(JOB['seed_tasks'])}")
source=source.replace("if __name__=='__main__':","Path(JOB['folder']).joinpath('tuning_gateway.json').write_text(json.dumps(dict(core_file=core.__file__,adapter=host.progress_adapter.__class__.__module__,config=JOB['automation488'],budget_unchanged=True)))\nif __name__=='__main__':")
exec(compile(source,str(ROOT/'scripts/experiment_gateway_round480.py'),'exec'))
