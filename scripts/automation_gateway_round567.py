"""Run parameter-only AutomationBench trials within the shared Skills request cap."""
import asyncio
import fcntl
import os
from pathlib import Path

R = Path('/cpfs01/pnx/power_agent')
scope = dict(__name__='automation_gateway567', __file__=str(__file__))
exec(compile((R/'scripts/experiment_gateway_round509.py').read_text(),
             str(R/'scripts/experiment_gateway_round509.py'), 'exec'), scope)
core = scope['core']
job = scope['JOB']
original = core.physical
slots = Path(job['automation_slots567'])
slots.mkdir(parents=True, exist_ok=True)

async def limited(client, path, payload, audit):
    selected = None
    while selected is None:
        for index in range(int(job.get('automation_physical_cap571', 2))):
            handle = (slots/str(index)).open('a')
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            selected = handle
            break
        if selected is None:
            await asyncio.sleep(.1)
    try:
        return await original(client, path, payload, audit)
    finally:
        selected.close()

core.physical = limited
if __name__ == '__main__':
    import uvicorn
    uvicorn.run(scope['host'].gateway.app, host='127.0.0.1',
                port=int(os.environ['RESEARCH_GATEWAY_PORT']), log_level='warning')
