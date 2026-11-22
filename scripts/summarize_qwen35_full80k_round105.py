"""Read-only trajectory and cost report after a registered full89 queue ends."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from scripts.shared_endpoint_actor_reservations import process_live


def write(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def summarize(tag, audit_path):
    evidence = json.loads(audit_path.read_text())
    analysis = json.loads((ROOT / f'artifacts/tb21_full80k_analysis_{tag}.json').read_text())
    pairs = evidence['pairs']
    assert set(p['task'] for p in pairs) == set(analysis['official_score_pairs']['tasks'])
    closed = [p for p in pairs if p['costs_complete']]
    events = [e for e in evidence['MH_events'] if e['task'] in {p['task'] for p in closed}]
    totals = {arm: {key: sum(p[arm + '_physical_RPC'][key] for p in closed)
                       for key in ('requests', 'known_input_tokens', 'known_output_tokens')}
              for arm in ('method', 'base')}
    chosen = sum(e['proposal_native_tokens'] if e['accepted'] else e['primary_native_tokens'] for e in events)
    discarded = sum(e['primary_native_tokens'] if e['accepted'] else e['proposal_native_tokens'] for e in events)
    costs = dict(pairs=len(closed), totals=totals, saved_MH_events=len(events),
                 saved_chosen_native_tokens=chosen, saved_discarded_native_tokens=discarded)
    if closed:
        costs['method_percent_difference'] = {
            key: 100 * (totals['method'][key] / totals['base'][key] - 1)
            for key in totals['base'] if totals['base'][key]}
        costs['discarded_fraction_of_method_output'] = discarded / totals['method']['known_output_tokens']
    return dict(at=datetime.now(timezone.utc).isoformat(), tag=tag,
                official_scores=analysis['official_score_pairs'], trajectory=evidence['summary'],
                cost_closed=costs,
                discordant_tasks=[dict(task=p['task'], method=p['method_reward'], base=p['base_reward'],
                                       completed_MH=p['MH_events'])
                                  for p in pairs if p['method_reward'] != p['base_reward']],
                unscored_cells=[dict(task=c['task'], arm=c['arm'],
                                     error=(c.get('exception') or {}).get('exception_type'),
                                     cleanup=c['cleanup'])
                                for c in analysis['unscored_or_invalid'] if c['raw_reward'] is None],
                retained_infrastructure_attempts=len(analysis['retained_infrastructure_attempts']),
                trajectory_artifact=str(audit_path), new_model_calls=0, formal_method_modified=False,
                limits=['Missing grades are not zeros; missing costs remain lower bounds.',
                        'Changed commands and disappearing error text do not establish repair or causal benefit.',
                        'Zero completed MH records do not exclude an interrupted update.',
                        'Finishing this local queue does not finish any pending remote experiment.'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', required=True)
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--audit', type=Path)
    args = parser.parse_args()
    artifacts = ROOT / 'artifacts'
    queue_path = artifacts / f'tb21_full80k_queue_{args.tag}.json'
    status_path = artifacts / f'qwen35_evidence_watcher_round105_{args.tag}.json'
    while True:
        queue = json.loads(queue_path.read_text())
        live_workers = [r['pid'] for r in queue['rows'] if process_live(r.get('pid'))]
        terminal = all(r['phase'] == 'driver_terminal' for r in queue['rows'])
        coordinator_live = process_live(queue['pid'])
        if terminal and not live_workers and not coordinator_live:
            break
        if not args.wait:
            raise RuntimeError('The registered queue has not finished.')
        phase = 'waiting_for_registered_queue' if coordinator_live or live_workers else 'coordinator_ended_before_all_rows_terminal'
        write(status_path, dict(at=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
                                phase=phase, coordinator_live=coordinator_live,
                                live_workers=len(live_workers), all_driver_terminal=terminal))
        if not coordinator_live and not live_workers:
            raise RuntimeError('Queue stopped before all registered trials ended; no final report emitted.')
        time.sleep(45)
    audit_path = args.audit or artifacts / f'qwen35_trajectory_round105_{args.tag}.json'
    if args.audit is None:
        from scripts import audit_qwen35_trajectory_round93 as audit
        audit.TAG, audit.OUTPUT = args.tag, audit_path
        audit.main()
    result = summarize(args.tag, audit_path)
    output = artifacts / f'qwen35_final_evidence_round105_{args.tag}.json'
    write(output, result)
    write(status_path, dict(at=result['at'], pid=os.getpid(), phase='local_queue_analysis_complete',
                            output=str(output), new_model_calls=0, overall_goal_completed=False))
    print(json.dumps(dict(output=str(output), scores={k: v for k, v in result['official_scores'].items()
                                                   if k != 'tasks'})), flush=True)


if __name__ == '__main__':
    main()
