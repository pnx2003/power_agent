"""Compare completed v68 arms using compact trial metadata and sampler events."""

import json
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = Path('/cpfs01/pnx/terminal-bench-2-1/jobs/tb-2-1-qwen-full2')


def result_metadata(path):
    # Rollout token arrays can occupy hundreds of MB. The numeric usage is in
    # the header; verifier/timing records follow the arrays at the file end.
    with path.open('rb') as f:
        header = f.read(32768).decode()
        f.seek(max(0, path.stat().st_size - 65536))
        footer = f.read().decode(errors='replace')
    decoder = json.JSONDecoder()
    def field(name, text):
        match = re.search(r'^    "' + name + r'":\s*', text, re.M)
        return decoder.raw_decode(text[match.end():])[0] if match else None
    usage = {}
    for key in ('n_input_tokens', 'n_cache_tokens', 'n_output_tokens'):
        match = re.search(r'^        "' + key + r'":\s*(\d+)', header, re.M)
        usage[key] = int(match[1]) if match else 0
    return dict(task=field('task_name', header).split('/')[-1],
                reward=(field('verifier_result', footer) or {}).get('rewards', {}).get('reward'),
                exception=field('exception_info', footer),
                finished_at=field('finished_at', footer),
                agent_execution=field('agent_execution', footer),
                result=str(path), **usage)


def events_for(row):
    counter = Counter()
    last = {}
    final = {}
    path = Path(row['result']).parent / 'agent/cumulative_mcmc_events.jsonl'
    if not path.exists():
        return row
    useful = {'exact_token_proposal', 'exact_token_stage_selected',
              'exact_token_proposal_budget_skip', 'exact_token_mcmc_deferred',
              'checkpoint_saved', 'tool_transition_cache_hit',
              'sampling_interrupted', 'environment_promoted', 'exact_token_capped_turn_no_action'}
    for line in path.open():
        kind = line.split('"', 4)[3]
        if kind not in useful:
            continue
        e = json.loads(line)
        if kind == 'exact_token_proposal':
            counter['proposals'] += 1
            counter['accepts'] += e['accepted']
            suffix = e['proposed_tokens'] - e['token_cut']
            counter['suffix_tokens'] += suffix
            counter['rejected_suffix_tokens'] += suffix * (not e['accepted'])
            counter['proposal_wall_seconds'] += e.get('proposal_wall_seconds', 0)
            counter['nonlocal_cuts'] += e['current_tokens'] - e['token_cut'] > 2048
            counter['partial_cuts'] += (e.get('cut_turn_offset') or 0) > 0
            counter['shortened_accepts'] += e['accepted'] and e['proposed_tokens'] < e['current_tokens']
            counter['length_change_accepts'] += e['accepted'] and e['proposed_tokens'] != e['current_tokens']
        elif kind == 'exact_token_stage_selected':
            last = e
            counter['stages'] += 1
        elif kind == 'exact_token_mcmc_deferred':
            counter['defer_' + e['reason']] += 1
        elif kind == 'checkpoint_saved':
            counter['checkpoint_wall_seconds'] += e.get('wall_seconds', 0)
            counter['checkpoints'] += 1
        elif kind == 'exact_token_proposal_budget_skip':
            counter['budget_skips'] += 1
        elif kind == 'tool_transition_cache_hit':
            counter['cache_hits'] += 1
        elif kind == 'exact_token_capped_turn_no_action':
            counter['capped_no_action_events'] += 1
        elif kind == 'environment_promoted':
            final = e
        elif kind == 'sampling_interrupted':
            row['interruption'] = {'reason': e.get('reason'), 'message': e.get('message')}
    row.update(sampling=dict(counter), last_stage={k: last.get(k) for k in
               ('total_tokens', 'total_turns', 'terminal', 'incumbent_generated_tokens',
                'proposal_generated_tokens', 'proposal_token_credit')},
               stop_reason=final.get('stop_reason'))
    return row


def main():
    jobs = {
        'credit': ['tb21-v68-token-mh-credit-completed-merged-20260930',
                   'tb21-v68-token-mh-credit-remaining85-20260930'],
        'scaled': ['tb21-v68-token-mh-scaled-20260930',
                   'tb21-v68-token-mh-scaled-extra3-20260930',
                   'tb21-v68-token-mh-scaled-remaining85-20260930'],
    }
    baseline = {}
    for p in sorted(BASE.glob('*/result.json')):
        r = result_metadata(p)
        if r['reward'] is not None and r['exception'] is None:
            previous = baseline.get(r['task'])
            if previous is None or r['finished_at'] > previous['finished_at']:
                baseline[r['task']] = r
    output = {'baseline_selection': 'latest completed scored trial without exception per task; historical retries differ', 'arms': {}}
    for arm, names in jobs.items():
        rows = [events_for(result_metadata(p)) for name in names
                for p in sorted((ROOT / 'jobs' / name).glob('*/result.json'))]
        assert len(rows) == len({r['task'] for r in rows}) == 89
        sampling = Counter()
        for r in rows:
            sampling.update(r.get('sampling', {}))
        paired = [r for r in rows if r['task'] in baseline and r['exception'] is None and r['reward'] is not None]
        for r in paired:
            r['baseline'] = baseline[r['task']]
        summary = dict(tasks=len(rows), passed=sum(r['reward'] == 1 for r in rows),
                       errors=dict(Counter((r['exception'] or {}).get('exception_type') for r in rows)),
                       n_input_tokens=sum(r['n_input_tokens'] for r in rows),
                       n_output_tokens=sum(r['n_output_tokens'] for r in rows),
                       n_cache_tokens=sum(r['n_cache_tokens'] for r in rows),
                       terminal_tasks=sum(bool(r.get('last_stage', {}).get('terminal')) for r in rows),
                       capped_no_action_tasks=sum(r.get('sampling', {}).get('capped_no_action_events', 0) > 0 for r in rows),
                       stop_reasons=dict(Counter(r.get('stop_reason') for r in rows)),
                       sampling=dict(sampling),
                       paired=dict(tasks=len(paired), power_passed=sum(r['reward'] == 1 for r in paired),
                                   baseline_passed=sum(r['baseline']['reward'] == 1 for r in paired),
                                   decode_ratio=sum(r['n_output_tokens'] for r in paired) / sum(r['baseline']['n_output_tokens'] for r in paired),
                                   regressions=[r['task'] for r in paired if r['baseline']['reward'] == 1 and r['reward'] == 0],
                                   gains=[r['task'] for r in paired if r['baseline']['reward'] == 0 and r['reward'] == 1]))
        output['arms'][arm] = dict(summary=summary, tasks=rows)
        print(arm, json.dumps(summary), flush=True)
    path = ROOT / 'artifacts/v68_full_diagnosis_20261002.json'
    path.write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    main()
