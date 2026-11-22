"""Temperature sensitivity must change one phase and retain the frozen reference."""
from dataclasses import asdict
import json
from pathlib import Path

from power_agent.research_sampling_round326 import POLICIES,stage_plan
from scripts.register_temperature_sweep_round337 import VARIANTS,extend,SOURCE
from scripts.run_terminal_research_round335 import build_config


def test_each_variant_changes_only_one_temperature():
    reference=asdict(POLICIES['method'])
    conditions=[(False,True,0),(False,True,8192),(True,True,0),(False,False,100)]
    for name in VARIANTS:
        values=asdict(POLICIES[name])
        changed=[k for k,v in values.items() if v!=reference[k]]
        assert len(changed)==1 and changed[0].endswith('_temperature')
        for recovery,thinking,tokens in conditions:
            p,phase,requested,stop=stage_plan(POLICIES[name],recovery,thinking,tokens,10000)
            q,old_phase,old_requested,old_stop=stage_plan(POLICIES['method'],recovery,thinking,tokens,10000)
            assert (phase,requested,stop)==(old_phase,old_requested,old_stop)
            assert {k:v for k,v in p.items() if k!='temperature'}=={k:v for k,v in q.items() if k!='temperature'}
            field=('explore_temperature' if recovery or (thinking and tokens>=8192) else 'short_temperature' if thinking else 'action_temperature')
            assert p['temperature']==values[field]


def test_sweep_keeps_existing_jobs_and_pairs_every_setting():
    root=Path('/cpfs01/pnx/power_agent/artifacts/research_supplement_round326_20261021')
    path=root/'plan_before_round337.json'
    before=json.loads((path if path.exists() else root/'plan.json').read_text())
    plan=extend(before)
    assert len(plan['jobs'])==111
    assert plan['jobs'][:75]==before['jobs']
    assert len({j['id'] for j in plan['jobs']})==111
    assert sum(len(j['tasks']) for j in plan['jobs'][75:])==672
    for name in VARIANTS:
        for benchmark in ['clawarena','skillsbench','terminalbench']:
            rows=[j for j in plan['jobs'][75:] if j['policy']==name and j['benchmark']==benchmark]
            assert {j['seed'] for j in rows}=={111,222}
            assert all(j['tasks']==before['diagnostic_tasks'][benchmark] for j in rows)
    assert extend(plan)==plan


def test_temperature_terminal_job_uses_separate_snapshot(tmp_path):
    original=dict(agent=dict(kwargs=dict(experiment_arm='hybrid_thought05')),environment=dict(kwargs={}),task={})
    config=build_config(original,dict(source_snapshot=str(SOURCE),policy='method_explore_t12',seed=111),'task','http://local:18610/v1','new',tmp_path)
    assert config['agent']['kwargs']['repair_index_path']==str(SOURCE/'repair_memory.json')
    assert config['agent']['kwargs']['experience_index_path']==str(SOURCE/'compiled_training_experience.json')
