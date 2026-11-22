"""Run the prespecified reversed check using vacant slots, at most four combined."""
import asyncio
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import validate_historical_trajectory_selection_round108 as experiment
OUT=ROOT/'artifacts/contract_priority_selection_round115_20261015'


def live(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except FileNotFoundError:return False


async def main():
    from scripts import shared_endpoint_actor_reservations as reservations
    runner=json.loads((OUT/'runner_pair_reasoned.json').read_text())
    protocol=json.loads((OUT/'protocol.json').read_text())
    registration=OUT/'reverse_order_registration.json'
    state=json.loads(registration.read_text()) if registration.exists() else dict(
        registered_at=datetime.now(timezone.utc).isoformat(),forward_pid=runner['pid'],
        pairs=protocol['pair_jobs'],same_prompt=True,same_native_reply_cap=96000,
        reason='Original protocol requires reversed order before a positive claim.')
    state.update(controller_pid=os.getpid(),scheduling_updated_at=datetime.now(timezone.utc).isoformat(),
                 scheduling='After all forward jobs have started, reuse vacant slots; forward plus reverse capped at four.')
    experiment.save(registration,state)
    while live(runner['pid']) and len(list((OUT/'scores/pair_reasoned').glob('*.json')))<protocol['pair_jobs']:
        await asyncio.sleep(15)
    acquire=reservations.acquire
    prefix=OUT.name+'-'
    def combined_admission(api_base,slots,job,kind,owner_pid=None):
        if str(job).startswith(prefix):
            endpoint=reservations.canonical_endpoint(api_base)
            with reservations.locked_registry() as registry:
                used=sum(r['slots'] for r in registry['reservations']
                         if r['endpoint']==endpoint and r['job'].startswith(prefix))
            if used+slots>4:return None
        return acquire(api_base,slots,job,kind,owner_pid)
    # Only this new process imports the wrapped admission. The forward worker
    # has no unstarted jobs when we reach this point and cannot add new slots.
    reservations.acquire=combined_admission
    experiment.OUT=OUT;experiment.PAIR_SYSTEM=protocol['prompts']['pair']
    await experiment.run(['pair_reasoned_reversed'])


if __name__=='__main__':asyncio.run(main())
