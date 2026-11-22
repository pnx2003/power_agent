"""Validate the expanded experimental matrix and actual threshold interventions."""
import json
from pathlib import Path
from scripts.extend_research_plan_round331 import expand
from power_agent.research_sampling_round326 import POLICIES, stage_plan


def original_plan():
    root = Path('/cpfs01/pnx/power_agent/artifacts/research_supplement_round326_20261021')
    path = root / 'plan_before_round331.json'
    return json.loads((path if path.exists() else root / 'plan.json').read_text())


def test_matrix_preserves_active_job_and_has_distinct_registered_conditions():
    before = original_plan()
    plan = expand(before)
    assert plan['jobs'][0] == before['jobs'][0]
    assert len(plan['jobs']) == 48
    assert len({j['id'] for j in plan['jobs']}) == 48
    assert len({(j['benchmark'],j['policy'],j['seed']) for j in plan['jobs']}) == 48
    assert expand(plan) == plan
    for benchmark in ('clawarena','skillsbench'):
        for policy in ('method','fixed_base','fixed_general','fixed_explore'):
            jobs = [j for j in plan['jobs'] if j['benchmark']==benchmark and j['policy']==policy]
            assert {j['seed'] for j in jobs} == {111,222,333}
            assert all(j['scope']=='full' for j in jobs)
            assert all(j['tasks']==jobs[0]['tasks'] for j in jobs)
        for policy in ('recovery_only','length_only','random_trigger','full_reply_recovery','temperature_only'):
            jobs = [j for j in plan['jobs'] if j['benchmark']==benchmark and j['policy']==policy]
            assert {j['seed'] for j in jobs} == {111,222}
            assert all(j['tasks']==plan['diagnostic_tasks'][benchmark] for j in jobs)


def test_boundaries_change_only_length_switch_and_preserve_action_and_recovery():
    for name, boundary in [('method_boundary4096',4096),('method',8192),('method_boundary16384',16384)]:
        policy = POLICIES[name]
        params,phase,count,natural = stage_plan(policy,False,True,0,24000)
        assert phase=='short_thought' and count==boundary and natural
        assert params['temperature']==.6
        params,phase,count,natural = stage_plan(policy,False,True,boundary,24000-boundary)
        assert phase=='long_thought' and params['temperature']==1. and params['top_p']==1.
        assert stage_plan(policy,False,False,20000,4000)==stage_plan(POLICIES['method'],False,False,20000,4000)
        assert stage_plan(policy,True,True,0,24000)==stage_plan(POLICIES['method'],True,True,0,24000)
