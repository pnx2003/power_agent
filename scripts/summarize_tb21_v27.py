"""Report rewards and internal sampler failures separately for the v27 retry."""

import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'configs/artifact_mcmc_v27_affected_manifest.json'


def main():
    manifest = json.loads(MANIFEST.read_text())
    job = ROOT / 'jobs' / manifest['job_name']
    source = {row['task']: row for row in manifest['tasks']}
    rows = []
    for path in sorted(job.glob('*/result.json')):
        data = json.loads(path.read_text())
        name = path.parent.name.split('__')[0]
        details = ((data.get('agent_result') or {}).get('metadata') or {}).get('cumulative_mcmc_power') or {}
        reward = ((data.get('verifier_result') or {}).get('rewards') or {}).get('reward')
        rows.append(dict(task=name, role=source[name]['role'], reward=reward,
                         source_reward=source[name]['source_reward'], full2_reward=source[name]['full2_reward'],
                         finished=bool(data.get('finished_at')),
                         outer_error=(data.get('exception_info') or {}).get('exception_type'),
                         sampler_stop=details.get('sampler_stop_reason'),
                         sampler_error=(details.get('sampler_error') or {}).get('exception_type'),
                         recovered_execution_errors=[
                             {key: error.get(key) for key in ['exception_type', 'sample_id']}
                             for error in details.get('recovered_execution_errors', [])],
                         final_selection=details.get('final_candidate_selection'),
                         archived_candidates=details.get('completed_candidate_count', 0)))
    completed = [row for row in rows if row['finished']]
    counts = Counter(row['role'] for row in completed)
    summary = dict(job=manifest['job_name'], total=manifest['task_count'],
                   completed=len(completed), successful=sum(row['reward'] == 1 for row in completed),
                   completed_by_role=dict(counts),
                   internal_errors=sum(bool(row['sampler_error']) for row in completed),
                   recovered_execution_errors=sum(len(row['recovered_execution_errors']) for row in completed),
                   tasks=rows)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
