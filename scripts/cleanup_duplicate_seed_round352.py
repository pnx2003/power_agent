"""Delete only stopped duplicate-seed VMs; keep all score and request artifacts."""
import concurrent.futures
import json
import os
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import run_research_supplement_round326 as campaign


def main():
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
        os.environ.pop(key,None)
    from dotenv import load_dotenv
    from agentbay import AgentBay
    from loguru import logger
    logger.remove();logger.disable('agentbay')
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
        os.environ.pop(key,None)
    audit=campaign.D/'analysis_round352';stopped=json.loads((audit/'stopped_duplicate_trials.json').read_text())
    sessions={row['session_id']:row['task'] for row in stopped['trials'] if row.get('session_id')}
    def cleanup(item):
        sid,task=item
        try:
            client=AgentBay();logger.disable('agentbay');found=client.get(sid)
            if not found.success:return dict(task=task,session_id=sid,already_unavailable=True)
            result=client.delete(found.session)
            return dict(task=task,session_id=sid,deleted=bool(result.success))
        except Exception as exc:return dict(task=task,session_id=sid,error_type=type(exc).__name__)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        receipts=list(pool.map(cleanup,sessions.items()))
    campaign.write(audit/'environment_cleanup.json',dict(at=campaign.now(),receipts=receipts))
    # Retain first-valid grades from completed attempts; interrupted attempts stay unknown.
    from scripts.run_terminal_research_round335 import summarize
    for job in stopped['jobs']:
        folder=campaign.D/'jobs'/job['id'];manifest=json.loads((folder/'terminal_manifest.json').read_text())
        selected=summarize(folder,job,manifest)
        campaign.write(folder/'terminal.json',dict(at=campaign.now(),phase='paused',reason='Single seed111 per setting requested.',
            completed_units=len(selected),pending=sorted(set(job['tasks'])-set(selected)),unknown_not_zero=True))
    print(json.dumps(dict(environments=len(receipts),deleted=sum(r.get('deleted',False) for r in receipts),
        already_unavailable=sum(r.get('already_unavailable',False) for r in receipts),errors=sum('error_type' in r or r.get('deleted') is False for r in receipts))))


if __name__=='__main__':main()
