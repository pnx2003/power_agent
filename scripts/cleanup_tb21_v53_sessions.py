"""Release only sessions recorded by the stopped v53 trial logs."""
import json
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from loguru import logger
from agentbay import AgentBay

ROOT = Path('/cpfs01/pnx/power_agent')


def main():
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    logger.remove()
    targets = []
    for tag in ('local', 'remote-147'):
        root = ROOT / f'jobs/exact-token-trajectory-v53-mh4-selected-full-{tag}-20260922'
        for log in root.glob('*__*/trial.log'):
            contents = log.read_text()
            if '[agentbay] session deleted' in contents:
                continue
            ids = re.findall(r'\[agentbay\] session=(s-[a-z0-9]+)', contents)
            if ids:
                targets.append(dict(trial=str(log.parent), session_id=ids[-1]))
    report = ROOT / 'logs/tb21_v53_stopped_sessions.json'
    report.write_text(json.dumps(targets, indent=2) + '\n')

    def remove(row):
        client = AgentBay()
        found = client.get(row['session_id'])
        if not found.success:
            return dict(row, deleted=False, lookup_error=found.error_message)
        result = client.delete(found.session)
        return dict(row, deleted=result.success, error=result.error_message)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(remove, targets))
    report.write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(dict(targets=len(results), deleted=sum(r['deleted'] for r in results))))


if __name__ == '__main__':
    main()
