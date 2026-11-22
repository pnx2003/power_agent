"""Recompute a fixed MH decision with the live repetition detector; no model calls."""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from power_agent.power_repetition import (
    REPETITION_POLICY,
    logged_repetition_steps,
    repetition_adjustment,
    repetition_matches,
)


def rescore(events_path, stage, iteration, penalties):
    samples, checkpoints, root = {}, {}, {}
    decision = None
    with events_path.open() as stream:
        for line in stream:
            if not line.endswith('\n'):
                break  # An active writer may not yet have finished the last record.
            event = json.loads(line)
            kind = event['event']
            if kind == 'root_snapshot':
                root = event
            elif kind == 'sample':
                samples[event['sample_id']] = event
            elif kind in ('checkpoint_saved', 'checkpoint_deferred'):
                checkpoints[event['sample_id']] = event
            elif kind == 'proposal' and event['stage'] == stage and event['iteration'] == iteration:
                decision = event
                break
    if decision is None:
        raise ValueError(f'No proposal for stage={stage}, iteration={iteration}')
    alpha = root['alpha']
    base_ratio = (
        alpha * (decision['proposed_base'] - decision['current_base'])
        + decision['current_proposal'] - decision['proposed_proposal']
        + math.log(len(decision['current_cut_points']) / len(decision['proposed_cut_points']))
    )
    logged_base = decision.get('power_log_acceptance_ratio', decision['log_acceptance_ratio'])
    if not math.isclose(base_ratio, logged_base, abs_tol=1e-6):
        raise ValueError('Original power ratio does not match recorded scores')
    matches = {
        branch: repetition_matches(logged_repetition_steps(
            decision[f'{branch}_sample_ids'], samples, checkpoints, root.get('cwd')))
        for branch in ('current', 'proposed')
    }
    delta = len(matches['current']) - len(matches['proposed'])
    rows = []
    for penalty in penalties:
        adjustment = repetition_adjustment(penalty, len(matches['current']), len(matches['proposed']))
        ratio = base_ratio + adjustment
        rows.append({
            'repetition_penalty': penalty, 'log_adjustment': adjustment,
            'log_acceptance_ratio': ratio, 'acceptance_probability': math.exp(min(0, ratio)),
            'accepted_with_original_uniform': decision['log_uniform'] < min(0, ratio),
        })
    return {
        'events': str(events_path.resolve()), 'stage': stage, 'iteration': iteration,
        'scope': 'fixed recorded proposal; not a rerun, success estimate, or verifier reward',
        'repetition_policy': REPETITION_POLICY, 'alpha': alpha,
        'proposal_temperature': root['proposal_temperature'],
        'original_log_acceptance_ratio': base_ratio, 'original_log_uniform': decision['log_uniform'],
        'current_repetition_matches': matches['current'],
        'proposed_repetition_matches': matches['proposed'],
        'repeat_count_advantage': delta,
        'penalty_for_50_percent_acceptance': max(0, (math.log(0.5) - base_ratio) / delta)
            if delta > 0 else None,
        'threshold_note': 'No penalty strength can improve this decision when the count advantage is zero.'
            if delta == 0 else 'Thresholds are sensitivity calculations, not tuned defaults.',
        'sweep': rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events', type=Path)
    parser.add_argument('--stage', type=int, default=6)
    parser.add_argument('--iteration', type=int, default=0)
    parser.add_argument('--penalties', type=float, nargs='+', default=[0, 1, 5, 10, 25, 50, 100])
    args = parser.parse_args()
    print(json.dumps(rescore(args.events, args.stage, args.iteration, args.penalties), indent=2))


if __name__ == '__main__':
    main()
