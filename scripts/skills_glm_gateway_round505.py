"""Frozen GLM tokenizer/tool parser, with parameter calibration and replica routing."""
import importlib,json,os,sys
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');JOB=json.loads(Path(os.environ['RESEARCH_JOB_FILE']).read_text());SOURCE=R/'artifacts/glm_baselines_round403_20261027/gateway_source';sys.path.insert(0,str(SOURCE))
import scripts,power_agent
scripts.__path__=[str(SOURCE/'scripts'),str(R/'scripts'),*scripts.__path__];power_agent.__path__=[str(SOURCE/'power_agent'),str(R/'power_agent'),*power_agent.__path__]
host=importlib.import_module('scripts.research_sampling_gateway_round326')
from power_agent.skills_glm_params_round505 import Adapter
from power_agent.glm_replica_balance_round502 import physical_balanced
host.progress_adapter=Adapter(host.progress_adapter,JOB['skills505']);host.names={name:i+1 for i,name in enumerate(JOB['seed_tasks'])};host.ordinals.clear()
physical=host.original_physical
async def routed(client,path,payload,audit):return await physical_balanced(physical,client,path,payload,audit,JOB['folder'])
host.original_physical=routed
Path(JOB['folder']).joinpath('tuning_gateway.json').write_text(json.dumps(dict(model=host.core.MODEL,adapter=host.progress_adapter.__class__.__module__,config=JOB['skills505'],profile=JOB['progress_profile'],canonical_task_indices=len(host.names),budget_unchanged=True)))
if __name__=='__main__':
 import uvicorn
 uvicorn.run(host.gateway.app,host='0.0.0.0',port=JOB['port'],log_level='warning')
