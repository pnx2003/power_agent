import asyncio
import json
from unittest.mock import patch

import pytest
from power_agent.native_request_slots_round348 import native_request_slot
from scripts import shared_endpoint_actor_reservations as registry
from scripts.register_native_pipeline_round348 import patch_driver


def test_physical_cap_is_eight_and_errors_release_the_slot(tmp_path):
    async def run():
        active=0;peak=0
        async def request(i):
            nonlocal active,peak
            async with native_request_slot('http://probe:18600/v1','trial',i):
                active+=1;peak=max(peak,active)
                try:
                    await asyncio.sleep(.02)
                    if i==0:raise RuntimeError('Transport failed')
                finally:active-=1
        results=await asyncio.gather(*(request(i) for i in range(24)),return_exceptions=True)
        assert isinstance(results[0],RuntimeError) and all(r is None for r in results[1:])
        assert peak==8 and active==0
    p=tmp_path/'registry.json'
    with patch.object(registry,'REGISTRY',p),patch.object(registry,'LOCK',tmp_path/'registry.lock'):
        asyncio.run(run())
        assert json.loads(p.read_text())['reservations']==[]


def test_frozen_driver_changes_admission_without_touching_sampling_or_grades():
    from pathlib import Path
    p=Path('/cpfs01/pnx/power_agent/artifacts/research_supplement_round326_20261021/terminal_source_round342/scripts/tb21_two_machine_round68.py')
    old=p.read_text();new=patch_driver(old)
    assert "async with native_request_slot(row['endpoint'],name,self._native_slot_serial)" in new
    for unchanged in ["await native.run()", "reward = result.verifier_result.rewards.get('reward')", "charged = actor.returned_budget.used"]:
        assert unchanged in old and unchanged in new
