"""Read actual inference load separately from queued/initializing benchmark actors."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
import time
import httpx
ROOT=Path('/cpfs01/pnx/power_agent');ART=ROOT/'artifacts';DEST=ART/'qwen35_capacity_round293_20261018'
HOSTS=[f'http://109.22.128.{n}:18600' for n in [162,148,147,157,161,144,150]]+['http://127.0.0.1:18610']
TAGS=['qwen35_extended_recovery_round288_20261018','qwen35_trajectory_sampling_round292_20261018','qwen35_missing_scores_refill_round289_20261018']


def load(host):
    try:
        response=httpx.get(host+'/get_load',timeout=8,trust_env=False);response.raise_for_status();rows=response.json()
        return dict(endpoint=host,running_requests=sum(r['num_reqs'] for r in rows),waiting_requests=sum(r['num_waiting_reqs'] for r in rows))
    except Exception as error:return dict(endpoint=host,error=repr(error))


def main():
    DEST.mkdir(exist_ok=True)
    while True:
        with ThreadPoolExecutor(max_workers=8) as pool:endpoints=list(pool.map(load,HOSTS))
        batches={};all_terminal=True
        for tag in TAGS:
            report=json.loads((ART/f'tb21_analysis_{tag}.json').read_text());terminal=report.get('terminal',report.get('refill_terminal'));planned=report.get('planned',report.get('refill_planned'))
            batches[tag]=dict(report_at=report['at'],terminal=terminal,planned=planned)
            all_terminal &= terminal==planned
        snapshot=dict(at=datetime.now(timezone.utc).isoformat(),endpoints=endpoints,batches=batches,
            total_running_requests=sum(r.get('running_requests',0) for r in endpoints),
            total_waiting_requests=sum(r.get('waiting_requests',0) for r in endpoints),
            scope='Actual model request load, not GPU utilization percentage. Environment setup and grading do not imply active inference. Read-only; no new model generation.')
        with (DEST/'history.jsonl').open('a') as stream:stream.write(json.dumps(snapshot)+'\n')
        temporary=DEST/'current.tmp';temporary.write_text(json.dumps(snapshot,indent=2)+'\n');temporary.replace(DEST/'current.json')
        if all_terminal:break
        time.sleep(20)


if __name__=='__main__':main()
