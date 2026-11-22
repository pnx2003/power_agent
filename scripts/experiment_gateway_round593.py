"""Install experimental controls after the common, corrected official gateway."""
import asyncio
import json
import os
from pathlib import Path

R = Path('/cpfs01/pnx/power_agent')
namespace = dict(__name__='configured_gateway593', __file__=str(R/'scripts/experiment_gateway_round509.py'))
exec(compile((R/'scripts/experiment_gateway_round509.py').read_text(), namespace['__file__'], 'exec'), namespace)
JOB, host, core = namespace['JOB'], namespace['host'], namespace['core']
from power_agent.evidence_controls_round593 import SkillsAblation, ScheduledClaw
if JOB.get('skills_ablation593'):
    host.progress_adapter = SkillsAblation(host.progress_adapter, JOB['skills_ablation593'])
if JOB.get('automation_ablation609'):
    from power_agent.automation_ablation_round609 import Adapter as AutomationAblation609
    host.progress_adapter = AutomationAblation609(host.progress_adapter, JOB['automation_ablation609'])
if JOB.get('claw_schedule593'):
    calibration = json.loads(Path(JOB['schedule_calibration593']).read_text())
    host.progress_adapter = ScheduledClaw(host.progress_adapter, JOB['claw_schedule593'], calibration, JOB['seed'])

if JOB.get('matched_output_budget593'):
    original_manager593 = core.manager
    spent593, locks593 = {}, {}
    async def budgeted_manager(client, body, arm, audit):
        root = next((m.get('content') for m in body['messages'] if m.get('role') == 'user'), None)
        key = json.dumps(root, sort_keys=True, ensure_ascii=False)
        async with locks593.setdefault(key, asyncio.Lock()):
            remaining = JOB['total_output_budget']-spent593.get(key, 0)
            if remaining <= 0:
                raise core.ContextWindowExceeded('context length: configured output token budget exhausted')
            clipped = dict(body, max_tokens=min(body.get('max_tokens',65536),remaining),
                           max_completion_tokens=min(body.get('max_completion_tokens',65536),remaining))
            try:
                result = await original_manager593(client, clipped, arm, audit)
            except RuntimeError as error:
                if 'shared output budget exhausted' not in str(error): raise
                raise core.ContextWindowExceeded('context length: configured output token budget exhausted') from error
            # Sentry reports actor plus detector/repair usage in the same response.
            spent593[key] = spent593.get(key,0)+result.get('usage',{}).get('completion_tokens',0)
            return result
    core.manager = budgeted_manager
Path(JOB['folder']).joinpath('evidence_gateway593.json').write_text(json.dumps(dict(
    policy=JOB['policy'], seed=JOB['seed'], model=core.MODEL, source=JOB['source'],
    skills_ablation=JOB.get('skills_ablation593'), automation_ablation=JOB.get('automation_ablation609'), schedule=JOB.get('claw_schedule593'),
    output_budget=JOB.get('total_output_budget'))))
if __name__ == '__main__':
    import uvicorn
    uvicorn.run(host.gateway.app, host='0.0.0.0', port=int(os.environ['RESEARCH_GATEWAY_PORT']),log_level='warning')
