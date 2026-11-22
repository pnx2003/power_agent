"""Read-only cloud session audit; no keys or SDK diagnostics in public output."""
import concurrent.futures,fcntl,json,os,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from agentbay import AgentBay
from loguru import logger
logger.remove();logger.disable('agentbay')
for k in list(os.environ):
    if k.lower() in ['http_proxy','https_proxy','all_proxy']:os.environ.pop(k)
DIRECTORY=ROOT/'artifacts/agentbay_key_pool_round395'
PRIVATE=Path('/cpfs01/pnx/.codex_lhy/agentbay_key_pool_round395.json')


def main():
    with (DIRECTORY/'safe_audit420.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        keys=json.loads(PRIVATE.read_text())['keys']
        while True:
            previous=json.loads((DIRECTORY/'audit.json').read_text())
            old={r['key_id']:r for r in previous['keys']}
            def query(key):
                row=dict(old[key[-6:]])
                try:
                    owned=key[-6:] in {'9a2e2d','94825e','f16e72','600b0c','580916','798cc7'}
                    result=AgentBay(api_key=key).list(limit=100 if owned else 1,status='RUNNING')
                    row['audit_query_success']=bool(result.success)
                    if result.success:
                        row.update(active_sessions=result.total_count,list_success=True,error=None)
                        if owned:
                            owners=DIRECTORY/'owners';owners.mkdir(exist_ok=True)
                            for session in result.session_ids:
                                (owners/(session['sessionId']+'.json')).write_text(json.dumps(dict(key_id=key[-6:])))
                except Exception:row['audit_query_success']=False
                return row
            with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool:rows=list(pool.map(query,keys))
            value=dict(at=datetime.now(timezone.utc).isoformat(),keys=rows,read_only=True)
            target=DIRECTORY/'audit.json';temp=target.with_suffix('.safe420.tmp')
            temp.write_text(json.dumps(value,indent=2));temp.replace(target)
            if '--once' in sys.argv:return
            time.sleep(float(os.environ.get('AGENTBAY_AUDIT_INTERVAL_SEC','60')))
if __name__=='__main__':main()
