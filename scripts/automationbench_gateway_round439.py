"""Use the frozen Qwen feedback gateway with AutomationBench task identities."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'artifacts/eight_node_round428_20261030/source/gateway_source'
sys.path.insert(0, str(SOURCE))
import scripts, power_agent
scripts.__path__ = [str(SOURCE / 'scripts'), *scripts.__path__]
power_agent.__path__ = [str(SOURCE / 'power_agent'), str(ROOT / 'power_agent'), *power_agent.__path__]
from scripts import research_sampling_gateway_round326 as gateway

inventory = json.loads(Path(os.environ['AUTOMATION439_INVENTORY']).read_text())
names = {task['user']: task['name'] for task in inventory['tasks']}
original = gateway.core.manager


async def identified_manager(client, body, arm, audit):
    user = next(m['content'] for m in body['messages'] if m['role'] == 'user')
    if isinstance(user, list):
        user = ''.join(p.get('text', '') for p in user if isinstance(p, dict))
    if user not in names:
        raise ValueError('AutomationBench request did not match a registered public task')
    return await original(client, body, arm, dict(audit, scenario=names[user],
        evaluation_benchmark='automationbench', adapter='native_official_client_round439'))


gateway.core.manager = identified_manager

if gateway.JOB.get('automation_adaptation') == 'cool_anchor442':
    from power_agent.automationbench_adaptation_round442 import install as adapt_automation
    adapt_automation(gateway)

if gateway.JOB.get('automation_phase_precision'):
    from power_agent.automationbench_phase_precision_round444 import install as phase_precision
    phase_precision(gateway)

if gateway.JOB.get('automation_guarded446'):
    from power_agent.automationbench_guarded_round446 import install as guarded_automation
    guarded_automation(gateway)

if os.environ.get('AUTOMATION_ELASTIC_POOL_ROUND441') == '1':
    from power_agent.elastic_qwen_slots_round441 import install
    from power_agent.claw_rehydrate_round440 import install as rehydrate
    install(gateway)
    if gateway.progress_adapter is not None:
        rehydrate(gateway.progress_adapter)

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(gateway.gateway.app, host='127.0.0.1',
                port=int(os.environ['RESEARCH_GATEWAY_PORT']), log_level='warning')
