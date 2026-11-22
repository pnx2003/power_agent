"""Read-only diagnostics of v27 search allocation and candidate diversity."""

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
JOB = ROOT / 'jobs/artifact-mcmc-power-v27-affected-8gpu-20260914'
BASE = Path('/cpfs01/pnx/terminal-bench-2-1/jobs/tb-2-1-qwen-full2')


def commands(sample):
    try:
        response = json.loads(sample['response'])
    except (ValueError, TypeError):
        return ()
    return tuple(c.get('keystrokes', '').strip() for c in response.get('commands', [])
                 if c.get('keystrokes', '').strip())


def elapsed(data):
    span = data.get('agent_execution') or {}
    if not span.get('started_at') or not span.get('finished_at'):
        return None
    return (datetime.fromisoformat(span['finished_at'])
            - datetime.fromisoformat(span['started_at'])).total_seconds()


def main():
    source = {x['task']: x for x in json.loads(
        (ROOT / 'configs/artifact_mcmc_v27_affected_manifest.json').read_text())['tasks']}
    rows = []
    totals = Counter()
    for result_path in sorted(JOB.glob('*/result.json')):
        data = json.loads(result_path.read_text())
        if not data.get('finished_at'):
            continue
        task = result_path.parent.name.split('__')[0]
        agent = data.get('agent_result') or {}
        meta = (agent.get('metadata') or {}).get('cumulative_mcmc_power') or {}
        events = []
        event_path = result_path.parent / 'agent/cumulative_mcmc_events.jsonl'
        if event_path.exists():
            for line in event_path.read_text().splitlines():
                try:
                    events.append(json.loads(line))
                except ValueError:
                    pass
        samples = {x['sample_id']: x for x in events if x['event'] == 'sample'}
        props = [x for x in events if x['event'] == 'proposal']
        archives = [x for x in events if x['event'] == 'completed_candidate_saved']
        c = Counter()
        distances = []
        for p in props:
            cut = p['cut_point']
            current = p['current_sample_ids'][cut:]
            proposed = p['proposed_sample_ids'][cut:]
            distances.append(len(current))
            c['proposals'] += 1
            c['accepted'] += bool(p['accepted'])
            c['last_two_turn_cut'] += len(current) <= 2
            c['no_command_proposed_suffix'] += not any(commands(samples[i]) for i in proposed)
            c['identical_suffix_commands'] += (tuple(commands(samples[i]) for i in current)
                                              == tuple(commands(samples[i]) for i in proposed))
            c['terminal_to_terminal'] += bool(samples[current[-1]].get('terminal')
                                              and samples[proposed[-1]].get('terminal'))
            c['repetition_nonzero'] += p.get('repetition_log_adjustment', 0) != 0
        for e in events:
            if e['event'] == 'proposal_failed':
                c['proposal_failed'] += 1
                c['proposal_failed_' + e.get('reason', 'unknown')] += 1
            if e['event'] == 'mcmc_deferred':
                c['defer_' + e.get('reason', 'unknown')] += 1
        signatures = set()
        for a in archives:
            # Exact action equality only; this is not filesystem equivalence.
            signatures.add(tuple(command for i in a['selected_sample_ids']
                                 for command in commands(samples[i])))
        totals.update(c)
        baseline_path = next(BASE.glob(task + '__*/result.json'), None)
        baseline = json.loads(baseline_path.read_text()) if baseline_path else {}
        proposal_seconds = meta.get('proposal_wall_seconds', 0)
        generation_seconds = sum(e.get('wall_seconds', 0) for e in events
                                 if e['event'] == 'model_generation')
        restores_seconds = sum(e.get('wall_seconds', 0) for e in events
                               if e['event'] == 'checkpoint_loaded')
        selection = meta.get('final_candidate_selection') or {}
        rows.append(dict(
            task=task, reward=((data.get('verifier_result') or {}).get('rewards') or {}).get('reward'),
            v26=source[task]['source_reward'], full2=source[task]['full2_reward'],
            stop=meta.get('sampler_stop_reason'), error=(data.get('exception_info') or {}).get('exception_type'),
            agent_seconds=elapsed(data), full2_agent_seconds=elapsed(baseline),
            output_tokens=agent.get('n_output_tokens', 0),
            full2_output_tokens=(baseline.get('agent_result') or {}).get('n_output_tokens', 0),
            sampled_turns=len(samples), retained_turns=meta.get('turns'),
            archived=len(archives), archive_unique_command_sequences=len(signatures),
            selector=selection.get('selected_candidate'), selector_reason=selection.get('reason'),
            proposal_seconds=proposal_seconds, generation_seconds=generation_seconds,
            checkpoint_restore_seconds=restores_seconds,
            proposal_budget_hit=proposal_seconds >= 5520,
            median_cut_distance=median(distances) if distances else None, counts=dict(c)))
    report = dict(checked_at=datetime.now(timezone.utc).isoformat(), job=JOB.name,
                  completed=len(rows), success=sum(x['reward'] == 1 for x in rows),
                  same_subset_v26=sum(x['v26'] == 1 for x in rows),
                  same_subset_full2=sum(x['full2'] == 1 for x in rows),
                  totals=dict(totals), rows=rows)
    output = ROOT / 'artifacts/tb21_v27_20260914/search_audit.json'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'rows'}, ensure_ascii=False))
    print('proposal_budget_hit', sum(x['proposal_budget_hit'] for x in rows))
    print('archive_zero_or_one', sum(x['archived'] <= 1 for x in rows))
    print('selectors', sum(bool(x['selector']) for x in rows))
    print('output', output)


if __name__ == '__main__':
    main()
