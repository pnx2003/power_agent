"""CPU-only signal coverage from public observations; never read grades."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT)]
from power_agent.screen_feedback_signal_round167 import ScreenFeedbackSignal, ERROR_LINE

ART = ROOT / 'artifacts'
DEST = ART / 'screen_feedback_signal_round167_20261016'


def main():
    DEST.mkdir(exist_ok=True)
    manifest = json.loads((ART / 'tb21_manifest_qwen35_two_endpoint_sampling_round162_20261016.json').read_text())
    sources = [r for r in manifest['rows'] if r['arm'] == 'feedback_recipe'] + manifest.get('implementation_attempts', [])
    cases = []
    for row in sources:
        path = Path(row['outcome']).parent / 'agent/cumulative_mcmc_events.jsonl'
        if not path.exists():
            continue
        # Snapshot complete public events while the source writer can be live.
        samples = [json.loads(line) for line in path.read_text().splitlines(keepends=True)
                   if line.endswith('\n') and json.loads(line).get('event') == 'sample'][:20]
        if samples:
            cases.append(dict(source=str(path), task=row['task'], samples=[dict(
                sample_id=s['sample_id'], observation=s['observation']) for s in samples]))
    protocol = dict(at=datetime.now(timezone.utc).isoformat(), cases=cases,
                    selection='Every registered feedback/prototype source with a published sample at snapshot time; first20 public observations. No outcome/reward fields read.',
                    independent_task_evidence=False, model_calls=0, environment_calls=0,
                    original64_policies_changed=False, candidate='screen_feedback_recipe')
    (DEST / 'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    records = []
    for case in cases:
        signal = ScreenFeedbackSignal()
        decisions = []
        for sample in case['samples']:
            observation = sample['observation']
            old = bool(ERROR_LINE.search(observation.rsplit('New Terminal Output:', 1)[-1]))
            params, recovery, added = signal.update(observation)
            decisions.append(dict(sample_id=sample['sample_id'], incremental_error=old,
                                  screen_delta_error=recovery, next_parameters=params,
                                  newly_visible_error_lines=[line for line in added.splitlines() if ERROR_LINE.match(line)]))
        records.append(dict(task=case['task'], source=case['source'], decisions=decisions))
    all_decisions = [d for r in records for d in r['decisions']]
    result = dict(at=datetime.now(timezone.utc).isoformat(), model_calls=0, environment_calls=0,
                  observations=len(all_decisions), sources=len(records), distinct_tasks=len({r['task'] for r in records}),
                  incremental_error_events=sum(d['incremental_error'] for d in all_decisions),
                  screen_delta_error_events=sum(d['screen_delta_error'] for d in all_decisions), records=records,
                  scope='Public-feedback coverage only; a detected error is not true action-Q information or proof that increasing diversity helps.')
    (DEST / 'analysis.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['records','scope']},indent=2))


if __name__ == '__main__':
    main()
