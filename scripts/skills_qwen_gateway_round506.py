"""Frozen GLM tokenizer/tool parser, with parameter calibration and replica routing."""
import importlib,json,os,sys
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');JOB=json.loads(Path(os.environ['RESEARCH_JOB_FILE']).read_text());SOURCE=R/'artifacts/automation_tune_round488_20261102/sources/qwen35/gateway_source';sys.path.insert(0,str(SOURCE))
import scripts,power_agent
scripts.__path__=[str(SOURCE/'scripts'),str(R/'scripts'),*scripts.__path__];power_agent.__path__=[str(SOURCE/'power_agent'),str(R/'power_agent'),*power_agent.__path__]
os.environ.setdefault('QWEN36_PRIMARY_BACKEND',JOB['endpoint'])
os.environ.setdefault('QWEN36_BACKENDS',','.join(JOB['endpoints']))
host=importlib.import_module('scripts.research_sampling_gateway_round326')
host.transport.ready_backends=lambda:list(JOB['endpoints'])
from power_agent.skills_glm_params_round505 import Adapter
from power_agent.qwen_request_balance_round506 import bounded
host.progress_adapter=Adapter(host.progress_adapter,JOB['skills505']);host.names={name:i+1 for i,name in enumerate(JOB['seed_tasks'])};host.ordinals.clear()
physical=host.original_physical
async def routed(client,path,payload,audit):return await bounded(physical,host.transport,client,path,payload,audit)
host.original_physical=routed
Path(JOB['folder']).joinpath('tuning_gateway.json').write_text(json.dumps(dict(model=host.core.MODEL,adapter=host.progress_adapter.__class__.__module__,config=JOB['skills505'],profile=JOB['progress_profile'],canonical_task_indices=len(host.names),budget_unchanged=True)))
if __name__=='__main__':
 import uvicorn
 uvicorn.run(host.gateway.app,host='0.0.0.0',port=JOB['port'],log_level='warning')
