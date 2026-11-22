"""Summarize formal reward and whether raw-evidence audit changed ranking."""

import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
JOB = ROOT/'jobs/artifact-mcmc-power-v30-adjudication-20260915'


def main():
    rows = []
    for result_path in sorted(JOB.glob('*/result.json')):
        result = json.loads(result_path.read_text())
        if result.get('exception_info'):
            continue
        config = json.loads((result_path.parent/'config.json').read_text())
        events_path = result_path.parent/'agent/cumulative_mcmc_events.jsonl'
        events = [json.loads(line) for line in events_path.read_text().splitlines()]
        final = next((event for event in reversed(events)
                      if event['event'] == 'final_candidate_selected'), {})
        rankings = [event for event in events if event['event'] == 'candidate_ranking']
        focused = [event for event in events
                   if event['event'] == 'contract_requirement_checked']
        changes = sum(event['decision']['ranking'][0]
                      != event['confirmation'].get('recommended_candidate')
                      for event in rankings)
        reward = result.get('verifier_result', {}).get('rewards', {}).get('reward')
        if reward is None:
            reward = result.get('reward')
        task = Path(config['task']['path']).name
        rows.append(dict(task=task, seed=config['agent']['kwargs']['sampling_seed'],
                         reward=reward, initial_rankings=len(rankings), audit_changes=changes,
                         focused_checks=len(focused),
                         focused_failures=sum(event.get('passes') is False for event in focused),
                         selected=final.get('selected_candidate'),
                         review_status=final.get('review_status'), trial=result_path.parent.name))
    counts = Counter(row['reward'] for row in rows)
    print(json.dumps(dict(finished=len(rows), rewards=dict(counts), trials=rows), indent=2))


if __name__ == '__main__':
    main()
