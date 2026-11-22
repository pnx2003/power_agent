import json
from pathlib import Path

from scripts.single_seed_queue_round352 import extend


def test_single_seed_reuses_existing_outputs_without_duplicate_settings():
    root=Path('/cpfs01/pnx/power_agent/artifacts/research_supplement_round326_20261021')
    path=root/'plan_before_round352.json'
    before=json.loads((path if path.exists() else root/'plan.json').read_text())
    result,deferred=extend(before)
    assert len(result['jobs'])==91 and len(deferred)==95
    assert {j['seed'] for j in result['jobs']}=={111}
    assert len({(j['benchmark'],j['policy']) for j in result['jobs']})==91
    assert extend(result)==(result,[])
    prior={j['id']:j for j in before['jobs']}
    expanded=set(result['single_seed_round352']['expanded_existing_jobs'])
    for job in result['jobs']:
        old=prior[job['id']]
        if job['id'] not in expanded:assert job==old
        else:
            assert job['tasks'][:len(old['tasks'])]==old['tasks']
            assert job['seed']==old['seed'] and job['policy_overrides']==old['policy_overrides']
            assert len(job['tasks'])=={'clawarena':19,'skillsbench':81}[job['benchmark']]
    assert len(result['terminal_priority_round345']['priority'])==6
    assert len(result['cross_benchmark_priority_round351']['promoted_jobs'])==12
    assert result['seeds']==[111]
    assert all(j['seed']!=111 for j in deferred)
