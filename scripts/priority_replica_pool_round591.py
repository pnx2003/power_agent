"""Backfill spare remote inference slots, then queue behind existing local work."""
import asyncio
import json
import os
from pathlib import Path
import time

from aiohttp import ClientError, ClientTimeout, web
from scripts import qwen35_ephemeral_pool_round584 as base

R = Path('/cpfs01/pnx/power_agent')
D = R/'artifacts/qwen35_claw_auto_followup_round591_20261113'
base.D = D/'pool'
OriginalPool = base.Pool


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def local_priority_pending():
    a = R/'artifacts'
    return (read(a/'qwen35_latest_transfer_round578_20261112/status.json').get('phase') not in ('complete','needs_attention')
        or read(a/'qwen35_sentry_current_setting_round589_20261113/status.json').get('phase') not in ('finished','needs_attention')
        or not (a/'infrastructure_repair_round588_20261113/proxy_disconnect_deployed.json').exists()
        or read(a/'automation_same_task_audit_round588_20261113/local/status.json').get('phase') != 'finished')


class Pool(OriginalPool):
    async def probe(self, url):
        await super().probe(url)
        row = self.nodes[url]
        if not row['ready']:
            return
        try:
            async with self.client.get(url+'/get_load',timeout=ClientTimeout(total=3)) as response:
                response.raise_for_status()
                rows = await response.json()
            row['observed_load'] = sum(x.get('num_reqs',0)+x.get('num_waiting_reqs',0) for x in rows)
            row['other_load'] = max(0,row['observed_load']-row['active'])
        except (ClientError, OSError, ValueError, asyncio.TimeoutError):
            row['observed_load'] = 12
            row['other_load'] = 12

    async def acquire(self, excluded, skills=False):
        import fcntl
        while True:
            # All surviving remotes must fill before falling back; unavailable
            # remotes never pin a task to its former host.
            surviving = [u for u in base.HOSTS if self.nodes[u]['ready']]
            available = [u for u in surviving if u not in excluded
                and self.nodes[u]['active']+self.nodes[u].get('other_load',12) < 10]
            if available:
                url = min(available,key=lambda u:(self.nodes[u]['active']+self.nodes[u].get('other_load',12),self.nodes[u]['last_used']))
                self.nodes[url]['active'] += 1
                self.nodes[url]['last_used'] = time.monotonic()
                return url,None
            if not surviving and self.nodes[base.LOCAL]['ready'] and not local_priority_pending():
                slots = R/'artifacts/qwen35_latest_transfer_round578_20261112/request_slots'
                for i in range(12):
                    handle = (slots/f'host_0_{i}').open('a')
                    try:
                        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        handle.close()
                        continue
                    self.nodes[base.LOCAL]['active'] += 1
                    return base.LOCAL,handle
            # A previously failed node can recover. Wait for the next health
            # probe rather than terminating a rollout with no surviving host.
            if excluded and any(self.nodes[u]['ready'] for u in excluded):
                excluded.clear()
            await asyncio.sleep(.25)


base.Pool = Pool

if __name__ == '__main__':
    app = web.Application(client_max_size=128*1024*1024)
    app.cleanup_ctx.append(base.lifetime)
    app.router.add_route('*','/{path:.*}',base.forward)
    web.run_app(app,host='127.0.0.1',port=18621,access_log=None)
