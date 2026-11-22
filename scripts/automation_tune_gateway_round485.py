"""Start an isolated AutomationBench candidate on the existing capped backends."""
import json,os
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent')
job=json.loads(Path(os.environ['RESEARCH_JOB_FILE']).read_text())
assert job['evaluation_benchmark']=='automationbench' and job.get('automation485')
source=(ROOT/'scripts/experiment_gateway_round480.py').read_text()
source=source.replace('from power_agent.automationbench_feedback_round468 import Adapter\n host.progress_adapter=Adapter(JOB[\'automation468\'])',"from power_agent.automationbench_recovery_round485 import Adapter\n host.progress_adapter=Adapter(JOB['automation468'],JOB['automation485'])")
assert 'automationbench_recovery_round485' in source
source=source.replace("core,transport=host.core,host.transport","core,transport=host.core,host.transport\nhost.names={name:i+1 for i,name in enumerate(JOB['seed_tasks'])}")
source=source.replace("if __name__=='__main__':","Path(JOB['folder']).joinpath('tuning_gateway.json').write_text(json.dumps(dict(core_file=core.__file__,adapter=host.progress_adapter.__class__.__module__,tuning=JOB['automation485'],budget_unchanged=True)))\nif __name__=='__main__':")
exec(compile(source,str(ROOT/'scripts/experiment_gateway_round480.py'),'exec'))
