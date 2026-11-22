"""Opt-in Claw precision variant; historical round593 gateways stay frozen."""
from pathlib import Path
import os

R=Path('/cpfs01/pnx/power_agent')
namespace=dict(__name__='configured_gateway630',__file__=str(R/'scripts/experiment_gateway_round593.py'))
exec(compile((R/'scripts/experiment_gateway_round593.py').read_text(),namespace['__file__'],'exec'),namespace)
job,host=namespace['JOB'],namespace['host']
if job.get('claw_precision630'):
    from power_agent.claw_precision_round630 import Adapter
    host.progress_adapter=Adapter(host.progress_adapter)
if __name__=='__main__':
    import uvicorn
    uvicorn.run(host.gateway.app,host='0.0.0.0',port=int(os.environ['RESEARCH_GATEWAY_PORT']),log_level='warning')
