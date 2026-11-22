import json
from pathlib import Path

from scripts.queue_cross_benchmark_round351 import extend,VARIANTS
from scripts.run_research_supplement_round326 import job_finished


def test_cross_benchmark_queue_preserves_existing_trials_and_base_pause():
    r=Path('/cpfs01/pnx/power_agent/artifacts/research_supplement_round326_20261021')
    before=json.loads((r/'plan_before_round351.json' if (r/'plan_before_round351.json').exists() else r/'plan.json').read_text())
    result=extend(before);meta=result['cross_benchmark_priority_round351']
    assert len(result['jobs'])==len(before['jobs'])+4
    by_id={j['id']:j for j in result['jobs']}
    assert all(by_id[j['id']]==j for j in before['jobs'])
    assert extend(result)==result
    assert len(meta['promoted_jobs'])==28
    positions={j['id']:i for i,j in enumerate(result['jobs'])}
    assert min(positions[name] for name in meta['promoted_jobs'])>max(positions[name] for name in meta['after_terminal_jobs'])
    assert max(positions[name] for name in meta['promoted_jobs'])<positions['51_terminalbench_method_s111']
    added=[by_id[name] for name in meta['added_jobs']]
    assert {j['policy'] for j in added}==set(VARIANTS)
    assert all(j['seed']==333 and len(j['tasks'])==81 and j['scope']=='full' for j in added)
    assert {j['id'] for j in result['jobs'] if j['policy'] in ('fixed_base','fixed_native')}=={j['id'] for j in before['jobs'] if j['policy'] in ('fixed_base','fixed_native')}


def test_expanded_terminal_scope_is_not_complete_at_old_checkpoint(tmp_path):
    path=tmp_path/'terminal.json'
    path.write_text(json.dumps(dict(phase='finished',completed_units=24)))
    assert not job_finished(tmp_path,dict(tasks=list(range(89))))
    assert job_finished(tmp_path,dict(tasks=list(range(24))))
    path.write_text(json.dumps(dict(phase='finished',completed_units=89)))
    assert job_finished(tmp_path,dict(tasks=list(range(89))))
