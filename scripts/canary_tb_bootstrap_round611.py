"""Check the real preloaded TB environment and unchanged runtime bootstrap."""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

R = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(R), '/cpfs01/pnx/terminal-bench-2-1']
P = R / 'artifacts/qwen35_evidence_priority_round593_20261114'
D = P / 'tb_bootstrap_repair611'

async def main(historical=False):
    global D
    if historical:
        D = D / 'historical'
    for key in list(os.environ):
        if key.lower() in ('http_proxy', 'https_proxy', 'all_proxy'):
            os.environ.pop(key)
    from dotenv import load_dotenv
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    from power_agent.agentbay_key_pool_round395 import install
    install()
    from harbor.models.task.task import Task
    from harbor.models.trial.paths import TrialPaths
    from power_agent.tb21_cache_transport_round448 import PreloadedTransportEnvironment
    if historical:
        from power_agent.tb21_historical_environment_round611 import PriorPreloadedEnvironment
        PreloadedTransportEnvironment = PriorPreloadedEnvironment
    f = P / 'remaining_bench_controls609/jobs/tb_fcd_s0_round609'
    cfg = json.loads(next((f / 'configs').glob('*circuit-fibsqrt*.json')).read_text())
    job = json.loads((f / 'job.json').read_text())
    os.environ['AGENTBAY_KEY_IDS'] = ','.join(job['key_ids'])
    os.environ['AGENTBAY_KEY_SOFT_CAP'] = str(job.get('agentbay_key_soft_cap', 200))
    task = Task(Path(cfg['task']['path']))
    D.mkdir(exist_ok=True)
    (D / 'canary').mkdir(exist_ok=True)
    state = dict(started=time.time(), phase='starting', image_id=cfg['environment']['kwargs']['image_id'])
    def save():
        (D / 'canary.json').write_text(json.dumps(state, indent=2))
    env = PreloadedTransportEnvironment(environment_dir=task.paths.environment_dir,
        environment_name='tb-bootstrap611', session_id='tb-bootstrap611',
        trial_paths=TrialPaths(D / 'canary'), task_env_config=task.config.environment,
        **cfg['environment']['kwargs'])
    upload = env._upload_to_vm
    async def tracked_upload(source, destination):
        state.update(phase='uploading', file=Path(source).name,
                     file_bytes=Path(source).stat().st_size, upload_started=time.time())
        save()
        await upload(source, destination)
        state.update(phase='uploaded', upload_seconds=time.time()-state['upload_started'])
        save()
    env._upload_to_vm = tracked_upload
    save()
    try:
        await env.start(force_build=False)
        result = await env.exec('/root/.local/bin/uv --version && /root/.local/bin/uvx --version && /root/.local/share/uv/python/cpython-3.13.9-linux-x86_64-gnu/bin/python3 --version', user='root', timeout_sec=30)
        state.update(phase='ready', passed=result.return_code == 0, versions=result.stdout,
                     elapsed=time.time()-state['started'])
        save()
    except Exception as exc:
        state.update(phase='failed', passed=False, error=type(exc).__name__ + ': ' + str(exc)[-1800:])
        save()
        raise
    finally:
        await env.stop(delete=True)
        state.update(cleanup_complete=True)
        save()

if __name__ == '__main__':
    asyncio.run(main('--historical' in sys.argv))
