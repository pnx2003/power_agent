import asyncio
import json
from types import SimpleNamespace

from scripts import run_skills_resume_round389 as resume
from scripts import shared_endpoint_actor_reservations as registry
from power_agent.native_request_slots_round348 import native_request_slot


def test_resume_preserves_valid_zero_and_requeues_only_failed_rows(tmp_path, monkeypatch):
    zero = dict(task='valid-zero', valid=True, reward=0.0, phase='terminal', attempts=[{'valid': True}])
    manifest = dict(rows=[zero, dict(task='missing', valid=False, phase='terminal', attempts=[{}]),
                         dict(task='live', valid=False, phase='running')])
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setattr(resume.runner, 'R', tmp_path)
    monkeypatch.setattr(resume, 'original_gateway', lambda *args: 'started')
    assert resume.resume_gateway(SimpleNamespace(gateway_port=19700), {}, tmp_path, []) == 'started'
    rows = json.loads((tmp_path/'manifest.json').read_text())['rows']
    assert rows[0] == zero
    assert rows[1]['phase'] == 'queued' and rows[1]['attempt_limit'] == 3
    assert rows[2]['phase'] == 'running'


def test_overlapping_batches_share_twelve_physical_slots(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, 'REGISTRY', tmp_path/'registry.json')
    monkeypatch.setattr(registry, 'LOCK', tmp_path/'registry.lock')
    config = tmp_path/'capacity.json'
    config.write_text(json.dumps({'endpoint_caps': {'probe:18600': 12}}))
    monkeypatch.setattr(registry, 'CAP_CONFIG', config)

    async def run():
        active = peak = 0

        async def request(i):
            nonlocal active, peak
            async with native_request_slot('http://probe:18600', f'batch{i % 3}', i):
                active += 1
                peak = max(peak, active)
                await asyncio.sleep(.02)
                active -= 1

        await asyncio.gather(*(request(i) for i in range(36)))
        assert peak == 12 and active == 0

    asyncio.run(run())
    assert json.loads((tmp_path/'registry.json').read_text())['reservations'] == []
