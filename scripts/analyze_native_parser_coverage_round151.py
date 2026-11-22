"""Count actual public parser feedback in the fixed140 native trajectories."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'artifacts'


def main():
    source = json.loads((ART / 'dense_prefix_value_bias_round141_20261016/protocol.json').read_text())
    records = []
    error_types = Counter()
    for name in sorted({c['source_outcome'] for c in source['cases']}):
        path = Path(name)
        outcome = json.loads(path.read_text())
        counts = Counter()
        errors = []
        with (path.parent / 'agent/cumulative_mcmc_events.jsonl').open() as stream:
            for line in stream:
                event = json.loads(line)
                if event.get('event') != 'sample':
                    continue
                observation = event['observation']
                ids = event['completion_token_ids']
                counts['published_replies'] += 1
                if observation.startswith('Previous response had parsing errors:'):
                    counts['actual_parser_error_replies'] += 1
                    counts['tokens_in_parser_error_replies'] += len(ids)
                    closed = 248069 in ids
                    counts['parser_error_with_thinking_close' if closed else 'parser_error_without_thinking_close'] += 1
                    if closed:
                        counts['after_thinking_tokens_in_error_replies'] += len(ids) - ids.index(248069) - 1
                    message = observation.split('\n\nNew Terminal Output:', 1)[0].split('\n\nPlease fix', 1)[0]
                    errors.append(dict(sample_id=event['sample_id'], published_tokens=len(ids), thinking_closed=closed,
                                       public_parser_feedback=message[:1800]))
                    for row in message.splitlines():
                        if row.startswith('ERROR:'):
                            error_types[row] += 1
                elif observation.startswith('Previous response had warnings:'):
                    counts['actual_parser_warning_replies'] += 1
        records.append(dict(task=outcome['task'], seed=outcome['seed'], reward=outcome['raw_reward'],
                            outcome=str(path), counts=dict(counts), errors=errors))
    groups = {}
    for name, rows in [('all', records), ('success', [r for r in records if r['reward'] == 1]),
                       ('failure', [r for r in records if r['reward'] == 0])]:
        totals = Counter()
        for row in rows:
            totals.update(row['counts'])
        groups[name] = dict(trajectories=len(rows), trajectories_with_parser_error=sum(r['counts'].get('actual_parser_error_replies', 0) > 0 for r in rows),
                           counts=dict(totals))
    result = dict(at=datetime.now(timezone.utc).isoformat(), source=str(ART / 'dense_prefix_value_bias_round141_20261016/protocol.json'),
                  groups=groups, error_types=dict(error_types), records=records, new_model_calls=0,
                  scope='Actual public transition feedback, not a new parser or official verifier. Fixed140 source cohort; no task or seed reselection.',
                  limitations=['Descriptive coverage is not a causal count of failures recoverable by constrained decoding.',
                               'Post-thinking JSON constraints cannot finish a reply that has not reached its thinking-close marker.',
                               'Only published replies are observed; interrupted native requests and their unknown final usage remain outside these counts.',
                               'Warnings do not mean failed execution or failed tasks.'])
    path = ART / 'native_parser_coverage_round151_20261016.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(path)
    print(json.dumps({k: v for k, v in result.items() if k not in ['records', 'error_types']}, indent=2))
    print(json.dumps(dict(sorted(error_types.items(), key=lambda item: -item[1])[:10]), indent=2))
    return result


if __name__ == '__main__':
    main()
