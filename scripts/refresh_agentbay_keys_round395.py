"""Refresh per-key live session counts without allocating benchmark environments."""
import concurrent.futures
import datetime as dt
import json
from pathlib import Path
import time
from dotenv import load_dotenv
load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
from agentbay import AgentBay
PRIVATE=Path('/cpfs01/pnx/.codex_lhy/agentbay_key_pool_round395.json')
DIRECTORY=Path('/cpfs01/pnx/power_agent/artifacts/agentbay_key_pool_round395')
def main():
    keys=json.loads(PRIVATE.read_text())['keys']
    while True:
        previous=json.loads((DIRECTORY/'audit.json').read_text())
        by_id={r['key_id']:r for r in previous['keys']}
        def query(key):
            r=AgentBay(api_key=key).list(limit=1,status='RUNNING')
            row=dict(by_id[key[-6:]],list_success=r.success,error=r.error_message)
            if r.success:row['active_sessions']=r.total_count
            return row
        with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool:rows=list(pool.map(query,keys))
        out=dict(at=dt.datetime.now(dt.timezone.utc).isoformat(),keys=rows)
        p=DIRECTORY/'audit.json';tmp=p.with_suffix('.refresh-tmp');tmp.write_text(json.dumps(out,indent=2));tmp.replace(p)
        time.sleep(300)
if __name__=='__main__':main()
