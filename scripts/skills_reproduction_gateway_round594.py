"""Reproduce the selected old native seed stream on the current corrected harness."""
import json
import os
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent')
namespace594=dict(__name__='configured_reproduction594',__file__=str(R/'scripts/experiment_gateway_round593.py'))
exec(compile((R/'scripts/experiment_gateway_round593.py').read_text(),namespace594['__file__'],'exec'),namespace594)
JOB,host=namespace594['JOB'],namespace594['host']
for task,ordinal in JOB.get('initial_ordinals594',{}).items():
    host.ordinals[(task,'main')]=int(ordinal)
Path(JOB['folder']).joinpath('reproduction_gateway594.json').write_text(json.dumps(dict(seed=JOB['seed'],initial_ordinals=JOB.get('initial_ordinals594'),tasks=JOB['tasks'])))
if __name__=='__main__':
    import uvicorn
    uvicorn.run(host.gateway.app,host='0.0.0.0',port=int(os.environ['RESEARCH_GATEWAY_PORT']),log_level='warning')
