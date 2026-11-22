"""Compact paired full2 comparison, including unfinished/failed trial accounting."""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.analyze_v68_results import result_metadata


ROOT = Path('/cpfs01/pnx/power_agent')


def check():
    manifest = json.loads((ROOT/'artifacts/v77_full89_launch_20261005.json').read_text())
    baseline = {r['task']: r for r in json.loads(
        (ROOT/'artifacts/full2_clean_latest_20261004.json').read_text())['tasks']}
    arms = []
    for a in manifest['arms']:
        state = json.loads(Path(a['queue_state']).read_text())
        rows = [result_metadata(p) for stage in a['stages']
                for p in Path(stage['job']).glob('*/result.json')]
        graded = [r for r in rows if r['reward'] is not None]
        paired = [r for r in graded if r['task'] in baseline and baseline[r['task']]['reward'] is not None]
        errors = Counter((r['exception'] or {}).get('exception_type', 'unknown')
                         for r in rows if r['exception'])
        active = []
        for stage in a['stages']:
            job = Path(stage['job'])
            for directory in job.iterdir() if job.exists() else []:
                if not directory.is_dir() or (directory/'result.json').exists():
                    continue
                info = dict(trial=directory.name, phase='environment_or_agent_setup')
                event_path = directory/'agent/cumulative_mcmc_events.jsonl'
                if event_path.exists():
                    with event_path.open() as stream:
                        head = stream.read(65536)
                    info['frozen_experience_target'] = 'training_experience_target_frozen' in head
                    info['phase'] = 'agent_execution'
                    # Tail only; long token arrays/events are never loaded whole.
                    with event_path.open('rb') as stream:
                        stream.seek(max(0,event_path.stat().st_size-65536))
                        tail = stream.read().decode(errors='replace').splitlines()
                    for line in reversed(tail):
                        if '"event": "exact_token_stage_selected"' in line:
                            event = json.loads(line)
                            info.update(last_stage=event['stage'],
                                        selected_tokens=event['total_tokens'],
                                        incumbent_tokens=event.get('incumbent_generated_tokens'),
                                        proposal_tokens=event.get('proposal_generated_tokens'))
                            break
                active.append(info)
        baseline_output = sum(baseline[r['task']]['n_output_tokens'] for r in paired)
        arms.append(dict(host=a['host'], beta=a['beta'], queue_status=state['status'],
            completed=len(rows), graded=len(graded), passed=sum(r['reward']==1 for r in graded),
            errors=dict(errors), completed_output_tokens=sum(r['n_output_tokens'] for r in rows),
            paired=dict(tasks=len(paired), method_pass=sum(r['reward']==1 for r in paired),
                full2_pass=sum(baseline[r['task']]['reward']==1 for r in paired),
                output_token_ratio=sum(r['n_output_tokens'] for r in paired)/baseline_output if baseline_output else None,
                gains=[r['task'] for r in paired if r['reward']==1 and baseline[r['task']]['reward']==0],
                losses=[r['task'] for r in paired if r['reward']==0 and baseline[r['task']]['reward']==1]),
            active=active, tasks=rows))
    report = dict(at=datetime.now(timezone.utc).isoformat(), arms=arms,
        costs='Returned online tokens; unfinished usage and offline compilation are reported separately',
        baseline_coverage=len(baseline), full_suite_claim=False)
    (ROOT/'artifacts/v77_current_results_20261005.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(at=report['at'],arms=[{k:v for k,v in a.items() if k!='tasks'} for a in arms]),indent=2))
    return report


if __name__ == '__main__':
    check()
