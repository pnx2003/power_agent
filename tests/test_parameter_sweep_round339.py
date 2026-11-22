"""Parameter sweeps preserve the reference and encode actual sampler settings."""
import asyncio
from dataclasses import asdict
import json
import math
from pathlib import Path
from types import SimpleNamespace

from scripts.register_parameter_sweep_round339 import extend,VARIANTS
from power_agent.research_sampling_round326 import POLICIES,stage_plan


def test_presence_and_filter_changes_have_declared_scope():
    default=POLICIES['method']
    for name,value in [('method_recovery_p025',.25),('method_recovery_p10',1.),('method_recovery_p15',1.5)]:
        p=POLICIES[name]
        assert stage_plan(p,True,True,0,100)[0]['presence_penalty']==value
        for thinking,tokens in [(True,0),(True,8192),(False,10)]:
            assert stage_plan(p,False,thinking,tokens,100)==stage_plan(default,False,thinking,tokens,100)
    for thinking,recovery,tokens in [(True,False,0),(True,False,8192),(False,False,20),(True,True,0)]:
        assert stage_plan(POLICIES['method_presence_all05'],recovery,thinking,tokens,100)[0]['presence_penalty']==.5
    for name,key,value in [('method_top_p09','top_p',.9),('method_top_p099','top_p',.99),('method_top_k40','top_k',40)]:
        assert stage_plan(POLICIES[name],True,True,0,100)[0][key]==value
        assert stage_plan(POLICIES[name],False,True,8192,100)==stage_plan(default,False,True,8192,100)


def test_priority_keeps_active_prefix_and_every_old_job():
    root=Path('/cpfs01/pnx/power_agent/artifacts/research_supplement_round326_20261021')
    path=root/'plan_before_round339.json';old=json.loads((path if path.exists() else root/'plan.json').read_text())
    current='03_skillsbench_fixed_base_s111';plan=extend(old,current)
    assert len(plan['jobs'])==159
    assert len({j['id'] for j in plan['jobs']})==159
    before={j['id']:j for j in old['jobs']};after={j['id']:j for j in plan['jobs']}
    assert all(after[k]==v for k,v in before.items())
    i=next(i for i,j in enumerate(old['jobs']) if j['id']==current)
    assert plan['jobs'][:i+1]==old['jobs'][:i+1]
    assert plan['jobs'][i+1]['id']=='04_skillsbench_method_s111'
    assert len(plan['parameter_sweep_round339']['priority_after_current'])==15
    assert extend(plan,current)==plan


def test_terminal_transport_uses_custom_filter_and_normalizes_its_support():
    from power_agent.code_recipe_sampling_round157 import CodeRecipeLLM,retained_mass
    async def exercise():
        observed=[];top=[[math.log(.001)-i*.01,i,None] for i in range(64)]
        async def post(payload):
            observed.append(payload)
            return dict(meta_info=dict(prompt_tokens=1,completion_tokens=1,
                output_token_logprobs=[[-7.,0,None]],output_top_logprobs=[top],finish_reason=dict(type='stop')))
        obj=SimpleNamespace(recipe_parameters=dict(temperature=.6,presence_penalty=.5,top_p=.99,top_k=40),
            enable_code_recipe=True,returned_budget=SimpleNamespace(allowance=lambda n:n,charge=lambda n:None),
            stop_token_ids=[],_post_generate=post,recipe_records=[],recipe_emit=lambda r:None)
        result=await CodeRecipeLLM._generate_suffix_at_temperature(obj,[1],1,SimpleNamespace(add_meta=lambda *a,**k:None),.6)
        params=observed[0]['sampling_params'];assert params['top_p']==.99 and params['top_k']==40
        mass,count=retained_mass(top,top_p=.99,top_k=40)
        assert count==40 and obj.recipe_records[0]['retained_counts']==[40]
        assert abs(result[1][0]-(-7-math.log(mass)))<1e-10
    asyncio.run(exercise())
