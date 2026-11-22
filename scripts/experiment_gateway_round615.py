"""Install selective feedback only for explicitly registered round615 jobs."""
import os
from pathlib import Path

R = Path('/cpfs01/pnx/power_agent')
namespace = dict(__name__='configured_gateway615', __file__=str(R / 'scripts/experiment_gateway_round593.py'))
exec(compile((R / 'scripts/experiment_gateway_round593.py').read_text(), namespace['__file__'], 'exec'), namespace)
from power_agent.selective_feedback_round615 import install_gateway
install_gateway(namespace['host'], namespace['JOB'])
import json
import shutil
job = namespace['JOB']
if job.get('selective_feedback615'):
    folder = Path(job['folder'])
    shutil.copyfile(R / 'power_agent/selective_feedback_round615.py', folder / 'executed_selective_feedback615.py')
    (folder / 'selective_policy615.json').write_text(json.dumps(dict(
        config=job['selective_feedback615'], component=job.get('selective_ablation615','main'),
        public_feedback_only=True, verifier_feedback_used=False), indent=2))
if __name__ == '__main__':
    import uvicorn
    uvicorn.run(namespace['host'].gateway.app, host='0.0.0.0', port=int(os.environ['RESEARCH_GATEWAY_PORT']), log_level='warning')
