"""Extract bounded decision excerpts from public successful TB2.1 traces."""

import json
from pathlib import Path
import re


ROOT = Path('data/public_terminal_references_20261005')
TASKS = Path('/cpfs01/pnx/terminal-bench-2-1/tasks')


def normalize(text):
    return re.sub(r'\s+', ' ', text).strip()


def main():
    records = []
    statistics = dict(trials=0, original_reward_successes=0, failures=0,
                      exception_trials=0, instruction_matches=0, indexed=0)
    for path in sorted((ROOT/'openguardrails/trajectories/terminus2').glob('*/result.json')):
        result = json.loads(path.read_text())
        statistics['trials'] += 1
        reward = (result.get('verifier_result') or {}).get('rewards',{}).get('reward')
        if result.get('exception_type'):
            statistics['exception_trials'] += 1
            continue
        if reward != 1:
            statistics['failures'] += 1
            continue
        statistics['original_reward_successes'] += 1
        task = result['task_name'].split('/')[-1]
        trajectory_path = path.parent/'agent/trajectory.json'
        if not trajectory_path.exists():
            continue
        trajectory = json.loads(trajectory_path.read_text())
        initial = next((s['message'] for s in trajectory['steps'] if s['source']=='user'), '')
        instruction = (TASKS/task/'instruction.md').read_text()
        matches = normalize(instruction) in normalize(initial)
        statistics['instruction_matches'] += matches
        if not matches:
            continue
        # Excerpts are historical plans, not claims that commands ran here.
        candidates = [normalize(s['message']) for s in trajectory['steps']
                      if s['source'] in ('agent','assistant') and s.get('message')]
        useful = [text for text in candidates if re.search(
            r'\b(implement|write|create|fix|compile|verify|test|algorithm|structure|correct)\b',
            text, re.I)]
        selected = (useful or candidates)[:6]
        excerpt = '\n'.join(text[:550] for text in selected)
        if not excerpt:
            continue
        records.append(dict(task_name=task, benchmark='terminal-bench-2.1',
            instruction=instruction, instruction_match=True, reported_reward=1,
            source='https://huggingface.co/datasets/openguardrails/terminal-bench-2.1-deepseek-v4-flash-trajectories',
            trajectory=str(trajectory_path), decision_excerpts=excerpt,
            summary_method='deterministic bounded historical message excerpts; no model distillation yet'))
    statistics['indexed'] = len(records)
    out=dict(scope='public same-task demonstrations available; cross-task selection also supported',
        statistics=statistics, records=records,
        caveat='Original public grades; not local re-verification. No online verifier/test files included.')
    path=ROOT/'reference_index.json'
    path.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(path=str(path),statistics=statistics),indent=2))


if __name__=='__main__':
    main()
