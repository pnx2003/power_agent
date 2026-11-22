"""Read-only trajectory audit; no evaluator feedback is fed into sampling."""

import argparse
import json
import math
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from power_agent.power_repetition import (
    logged_repetition_steps,
    repetition_adjustment,
    repetition_matches,
)


def audit(root):
    report = {'timestamp': datetime.now(UTC).isoformat(),
              'job': str(root), 'trials': [], 'issues': []}
    totals = Counter()
    for trial in sorted(p for p in root.iterdir() if p.is_dir()):
        events = []
        path = trial / 'agent/cumulative_mcmc_events.jsonl'
        if path.exists():
            with path.open() as stream:
                for line in stream:
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        if line.endswith('\n'):
                            report['issues'].append([trial.name, 'malformed event'])
        counts = Counter(e['event'] for e in events)
        totals.update(counts)
        samples = {e['sample_id']: e for e in events if e['event'] == 'sample'}
        root_event = next((e for e in events if e['event'] == 'root_snapshot'), {})
        checkpoint_events = {e['sample_id']: e for e in events
                             if e['event'] in ('checkpoint_saved', 'checkpoint_deferred')}
        discarded = {e['sample_id']: e for e in events
                     if e['event'] == 'generation_incomplete' and e.get('discarded')}
        saved = {e['sample_id'] for e in events if e['event'] == 'checkpoint_saved'}
        saved.add(0)
        deferred = {e['sample_id'] for e in events if e['event'] == 'checkpoint_deferred'}

        def check(condition, message, trial_name=trial.name):
            if not condition:
                report['issues'].append([trial_name, message])

        loaded = None
        prefix = None
        check(not discarded.keys() & samples.keys(), 'discarded generation counted as action')
        check(not discarded.keys() & saved, 'discarded generation has checkpoint')
        for e in events:
            kind = e['event']
            if kind == 'checkpoint_loaded':
                loaded = e
                check(e['sample_id'] in saved and e['sample_id'] not in deferred,
                      'loaded unfinished or missing checkpoint')
            elif kind == 'prefix_reused':
                prefix = e['context_sample_ids']
                check(loaded is not None and loaded['sample_id'] == (prefix[-1] if prefix else 0),
                      'loaded checkpoint does not match prefix')
                check(e['prefix_commands_reexecuted'] == 0, 'prefix replay')
            elif kind == 'proposal':
                current, proposed = e['current_sample_ids'], e['proposed_sample_ids']
                check(not discarded.keys() & set(current + proposed), 'discarded generation entered MH')
                cuts, reverse_cuts = e['current_cut_points'], e['proposed_cut_points']
                def expected(ids, saved_ids=saved):
                    return [i for i in range(len(ids)) if i == 0 or ids[i - 1] in saved_ids]
                check(cuts == expected(current) and reverse_cuts == expected(proposed), 'cut set mismatch')
                check(e['cut_point'] in cuts and e['cut_point'] in reverse_cuts, 'invalid MH cut')
                check(current[:e['cut_point']] == proposed[:e['cut_point']] == prefix, 'prefix mismatch')
                ratio = (root_event.get('alpha', 2) * (e['proposed_base'] - e['current_base'])
                         + e['current_proposal'] - e['proposed_proposal']
                         + math.log(len(cuts) / len(reverse_cuts)))
                if 'repetition_penalty' in e:
                    repeat_counts = {}
                    for branch in ('current', 'proposed'):
                        matches = repetition_matches(logged_repetition_steps(
                            e[f'{branch}_sample_ids'], samples, checkpoint_events,
                            root_event.get('cwd')))
                        check(matches == e[f'{branch}_repetition_matches'], 'repetition evidence mismatch')
                        repeat_counts[branch] = len(matches)
                    adjustment = repetition_adjustment(e['repetition_penalty'],
                                                       repeat_counts['current'], repeat_counts['proposed'])
                    check(e['repetition_penalty'] == root_event.get('repetition_penalty', 0),
                          'repetition configuration mismatch')
                    check(math.isclose(ratio, e['power_log_acceptance_ratio'], abs_tol=1e-6),
                          'original power ratio mismatch')
                    check(math.isclose(adjustment, e['repetition_log_adjustment'], abs_tol=1e-6),
                          'repetition adjustment mismatch')
                    ratio += adjustment
                check(math.isclose(ratio, e['log_acceptance_ratio'], abs_tol=1e-6), 'MH ratio mismatch')
                check(e['accepted'] == (e['log_uniform'] < min(0, ratio)), 'MH decision mismatch')
                for ids, base, proposal in ((current, 'current_base', 'current_proposal'),
                                             (proposed, 'proposed_base', 'proposed_proposal')):
                    check(math.isclose(sum(sum(samples[i]['base_logprobs']) for i in ids),
                                       e[base], abs_tol=1e-6), 'base score mismatch')
                    check(math.isclose(sum(sum(samples[i]['proposal_logprobs']) for i in ids),
                                       e[proposal], abs_tol=1e-6), 'proposal score mismatch')
            elif kind == 'environment_promoted':
                ids = e['selected_sample_ids']
                retained = json.loads((trial / 'agent/accepted_state.json').read_text())
                check(ids == retained['selected_sample_ids'], 'retained state mismatch')
                trajectory = trial / 'agent/trajectory.json'
                if trajectory.exists():
                    data = json.loads(trajectory.read_text())
                    steps = [s for s in data['steps'] if s['source'] == 'agent']
                    check(len(steps) == len(ids), 'publication length mismatch')
                    check(all(s['metrics']['completion_token_ids'] == samples[i]['completion_token_ids']
                              for s, i in zip(steps, ids, strict=False)), 'publication token mismatch')
                    if not counts['sampling_interrupted']:
                        generations = [s for s in events if s['event'] == 'model_generation']
                        usage = (sum(s['output_tokens'] for s in generations)
                                 if generations and all('output_tokens' in s for s in generations)
                                 else sum(len(s['completion_token_ids']) for s in samples.values()))
                        check(data['final_metrics']['total_completion_tokens'] ==
                              usage, 'usage mismatch')
        results = trial / 'result.json'
        result = json.loads(results.read_text()) if results.exists() else {}
        stages = [e for e in events if e['event'] == 'stage_selected']
        report['trials'].append({
            'trial': trial.name, 'events': dict(counts),
            'reward': (result.get('verifier_result') or {}).get('rewards'),
            'exception': (result.get('exception_info') or {}).get('exception_type'),
            'last_event': events[-1]['event'] if events else None,
            'last_timestamp': events[-1]['timestamp'] if events else None,
            'selected_turns': stages[-1]['total_turns'] if stages else None,
            'output_limit_samples': [i for i, s in samples.items() if len(s['completion_token_ids']) >= 80000],
            'interruptions': [{'reason': e.get('reason'), 'message': e.get('message')}
                              for e in events if e['event'] == 'sampling_interrupted'],
        })
    report['events'] = dict(totals)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('job', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--delay-seconds', type=float, default=0)
    args = parser.parse_args()
    time.sleep(args.delay_seconds)
    result = audit(args.job)
    payload = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(payload + '\n')
    print(payload)
    raise SystemExit(bool(result['issues']))
