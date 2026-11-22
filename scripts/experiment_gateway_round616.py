"""Reuse frozen gateway behavior and install the registered matched Auto gate."""
import json
import os
from pathlib import Path
import shutil

R=Path('/cpfs01/pnx/power_agent')
namespace=dict(__name__='configured_gateway616',__file__=str(R/'scripts/experiment_gateway_round615.py'))
exec(compile((R/'scripts/experiment_gateway_round615.py').read_text(),namespace['__file__'],'exec'),namespace)
base=namespace['namespace']
job,host=base['JOB'],base['host']
if job.get('feedback_gate616'):
    from power_agent.feedback_gate_round616 import AutomationGate
    host.progress_adapter=AutomationGate(job['automation468'],job['feedback_gate616'],job.get('feedback_ablation616','main'))
    folder=Path(job['folder'])
    shutil.copyfile(R/'power_agent/feedback_gate_round616.py',folder/'executed_feedback_gate616.py')
    (folder/'feedback_gate616.json').write_text(json.dumps(dict(gate=job['feedback_gate616'],sampling=job['automation468'],verifier_feedback_used=False),indent=2))
if __name__=='__main__':
    import uvicorn
    uvicorn.run(host.gateway.app,host='0.0.0.0',port=int(os.environ['RESEARCH_GATEWAY_PORT']),log_level='warning')
