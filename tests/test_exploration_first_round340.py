"""Exercise actual adapter transitions and the ordering of exploratory replications."""
import json
from pathlib import Path
from unittest.mock import patch

from power_agent.research_sampling_round326 import POLICIES, stage_plan
from scripts import clawarena_paired_proxy_round307 as core
from scripts.register_exploration_first_round340 import extend, VARIANTS


def test_priority_preserves_active_work_and_defers_ablations():
    root = Path('/cpfs01/pnx/power_agent/artifacts/research_supplement_round326_20261021')
    old = json.loads((root/'plan_before_round340.json' if (root/'plan_before_round340.json').exists()
                      else root/'plan.json').read_text())
    plan = extend(old, '03_skillsbench_fixed_base_s111')
    assert len(plan['jobs']) == 174
    assert len({j['id'] for j in plan['jobs']}) == 174
    original = {j['id']: j for j in old['jobs']}
    assert all(j == original[j['id']] for j in plan['jobs'] if j['id'] in original)
    index = next(i for i,j in enumerate(plan['jobs']) if j['id']=='03_skillsbench_fixed_base_s111')
    assert plan['jobs'][:index+1] == old['jobs'][:index+1]
    assert [j['policy'] for j in plan['jobs'][index+1:index+4]] == VARIANTS
    first_ablation = next(i for i,j in enumerate(plan['jobs']) if j['policy']=='recovery_only')
    new_indices = [i for i,j in enumerate(plan['jobs']) if j.get('tuning_revision')=='round340']
    assert max(new_indices) < first_ablation
    assert extend(plan, '03_skillsbench_fixed_base_s111') == plan


def test_recovery_changes_action_and_releases_on_next_clean_reply():
    for name in VARIANTS:
        p = POLICIES[name]
        normal = stage_plan(p,False,False,30,100)[0]
        recovery = stage_plan(p,True,False,30,100)[0]
        assert normal['temperature'] >= .8 and normal['presence_penalty'] == .5
        assert recovery['temperature'] > normal['temperature']
        assert stage_plan(p,False,False,30,100)[0] == normal
        assert stage_plan(p,False,True,127,100)[2] == 1
        params,phase,_,_ = stage_plan(p,False,True,128,100)
        assert phase == 'long_thought' and params['temperature'] == p.explore_temperature


def test_adapter_continues_after_128_tokens_without_forcing_thought_end():
    import asyncio
    async def exercise():
        class Tokenizer:
            def apply_chat_template(self,*a,**k):return [42]*10
            def decode(self,*a,**k):return 'done'
        class Parser:
            def __init__(self,**k):pass
            def parse_non_stream(self,text):return '',text
        seen=[]
        async def physical(client,path,payload,audit):
            p=payload['sampling_params'];seen.append((audit['phase'],p))
            ids=([43]*128 if len(seen)==1 else [43,core.THINK_END] if len(seen)==2
                 else [44,core.EOS[0]])
            return dict(meta_info=dict(prompt_tokens=len(payload['input_ids']),completion_tokens=len(ids),
                cached_tokens=0,output_token_logprobs=[[0,t,None] for t in ids],
                finish_reason=dict(type='length' if len(seen)==1 else 'stop')))
        with patch.object(core,'TOKENIZER',Tokenizer()),patch.object(core,'ReasoningParser',Parser), \
             patch.object(core,'physical',physical),patch.object(core,'emit'), \
             patch.object(core,'tool_error',return_value=[]):
            result=await core.manager(None,dict(messages=[dict(role='user',content='Continue')],max_tokens=400),
                'thought05',dict(sampling_policy='method_explore_first',random_draw=.9,native_seed=123))
        assert [phase for phase,_ in seen] == ['short_thought','long_thought','action']
        assert [p['temperature'] for _,p in seen] == [1.,1.2,1.]
        assert result['usage']['completion_tokens'] == 132
        assert result['usage']['prompt_tokens'] == 10
        assert [p['sampling_seed'] for _,p in seen] == [123,124,125]
    asyncio.run(exercise())
