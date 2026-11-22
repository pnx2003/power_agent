"""Summarize the frozen factorial manifest without merging historical retries."""

import json
from collections import Counter
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT/'configs/artifact_mcmc_v29_factorial_manifest.json').read_text())
    job = ROOT/'jobs'/manifest['job_name']
    rows = []
    for path in sorted(job.glob('*/result.json')):
        data = json.loads(path.read_text())
        config = data['config']['agent']
        arm = config['name'].removeprefix('v29-')
        seed = config['kwargs']['sampling_seed']
        agent = data.get('agent_result') or {}
        meta = (agent.get('metadata') or {}).get('cumulative_mcmc_power') or {}
        span = data.get('agent_execution') or {}
        seconds = ((datetime.fromisoformat(span['finished_at'])-datetime.fromisoformat(span['started_at'])).total_seconds()
                   if span.get('finished_at') and span.get('started_at') else None)
        rows.append(dict(arm=arm, seed=seed, task=path.parent.name.split('__')[0],
            finished=bool(data.get('finished_at')),
            reward=((data.get('verifier_result') or {}).get('rewards') or {}).get('reward'),
            error=(data.get('exception_info') or {}).get('exception_type'),
            agent_seconds=seconds, output_tokens=agent.get('n_output_tokens'),
            input_tokens=agent.get('n_input_tokens'), selected=meta.get('final_candidate_selection'),
            publication_complete=meta.get('retained_state_published'),
            repair_rounds=meta.get('repair_rounds'), result_path=str(path)))
    cells = {}
    for arm in manifest['cells']:
        finished = [r for r in rows if r['arm']==arm and r['finished']]
        cells[arm] = dict(expected=12, finished=len(finished), passed=sum(r['reward']==1 for r in finished),
            errors=dict(Counter(r['error'] for r in finished if r['error'])),
            agent_hours=round(sum(r['agent_seconds'] or 0 for r in finished)/3600, 3),
            output_tokens=sum(r['output_tokens'] or 0 for r in finished))
    paired = {}
    by_key = {(r['arm'],r['task'],r['seed']):r for r in rows if r['finished']}
    for left,right in [('single_review','single'),('mcmc','single'),
                       ('mcmc_review','mcmc'),('mcmc_review','single_review')]:
        counts = Counter()
        for task in manifest['task_names']:
            for seed in manifest['seeds']:
                a,b = by_key.get((left,task,seed)),by_key.get((right,task,seed))
                if a and b:
                    counts['completed_pairs'] += 1
                    delta = int(a['reward']==1)-int(b['reward']==1)
                    counts['wins' if delta>0 else 'losses' if delta<0 else 'ties'] += 1
        paired[left+'_vs_'+right] = dict(counts)
    report = dict(job=str(job), cells=cells, paired=paired, trials=rows)
    output = ROOT/'artifacts/tb21_v29_20260915/results.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(cells=cells, paired=paired, result_file=str(output)), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
