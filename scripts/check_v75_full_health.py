"""Read both v75 stages as one disjoint 89-task experiment per host."""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.analyze_v68_results import result_metadata
from scripts.check_v75_health import inspect_arm


def main():
    manifest = json.loads(Path('artifacts/v75_full89_launch_20261004.json').read_text())
    arms = []
    for arm in manifest['arms']:
        queue = json.loads(Path(arm['queue_state']).read_text())
        jobs = [arm['pilot_job'], arm['remaining_job']]
        rows = [result_metadata(p) for job in jobs for p in Path(job).glob('*/result.json')]
        assert len({r['task'] for r in rows}) == len(rows), 'Duplicate task attempts'
        scored = [r for r in rows if r['reward'] is not None and r['exception'] is None]
        stages = [inspect_arm(dict(host=arm['host'], temperature=arm['temperature'],
            alpha=arm['alpha'], job=jobs[0], pid=arm['pilot_pid']))]
        if queue.get('remaining_pid'):
            stages.append(inspect_arm(dict(host=arm['host'],temperature=arm['temperature'],
                alpha=arm['alpha'],job=jobs[1],pid=queue['remaining_pid'])))
        queue_proc = Path(f"/proc/{arm['queue_pid']}")
        arms.append(dict(host=arm['host'],temperature=arm['temperature'],
            total_tasks=89, reused_pilot_tasks=16, remaining_tasks=73,
            queue_alive=queue_proc.exists() and queue_proc.joinpath('stat').read_text().split()[2]!='Z',
            queue=queue,completed_attempts=len(rows),normal_graded=len(scored),
            passed=sum(r['reward']==1 for r in scored),
            exceptions=dict(Counter(r['exception']['exception_type'] for r in rows if r['exception'])),
            returned_output_tokens=sum(r['n_output_tokens'] for r in rows),
            stages=[{k:v for k,v in s.items() if k!='runtime_configurations'} for s in stages]))
    report=dict(at=datetime.now(timezone.utc).isoformat(),arms=arms)
    Path('artifacts/v75_full89_health_20261004.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
