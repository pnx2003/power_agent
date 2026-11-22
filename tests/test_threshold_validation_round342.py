import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from power_agent.research_sampling_round326 import policy_for
from scripts.register_threshold_validation_round342 import extend,GRIDS


def test_grid_is_paired_and_changes_only_the_length_threshold():
    root=Path('/cpfs01/pnx/power_agent/artifacts/research_supplement_round326_20261021')
    path=root/'plan_before_round342.json'
    before=json.loads((path if path.exists() else root/'plan.json').read_text())
    after=extend(before,'03_skillsbench_fixed_base_s111')
    assert len(after['jobs'])==194 and len({j['id'] for j in after['jobs']})==194
    old={j['id']:j for j in before['jobs']};new={j['id']:j for j in after['jobs']}
    assert all(new[k]==v for k,v in old.items())
    cells=after['threshold_validation_round342']['cells'];assert len(cells)==24
    for benchmark,grid in GRIDS.items():
        for seed in [111,222]:
            rows=[c for c in cells if c['benchmark']==benchmark and c['seed']==seed]
            assert sorted(c['boundary'] for c in rows)==grid
            tasks=[];settings=[]
            for cell in rows:
                job=new[cell['job']];tasks.append(job['tasks'])
                policy=policy_for(job['policy'],job.get('policy_overrides'))
                assert policy.length_boundary==cell['boundary']
                settings.append({k:v for k,v in vars(policy).items() if k!='length_boundary'})
            assert all(t==tasks[0] for t in tasks)
            assert all(p==settings[0] for p in settings)


def test_claw_adapter_switches_at_every_grid_boundary_and_preserves_action():
    from scripts import clawarena_paired_proxy_round307 as core
    async def exercise():
        class Tokenizer:
            def apply_chat_template(self,*a,**k):return [42]*10
            def decode(self,*a,**k):return 'done'
        class Parser:
            def __init__(self,**k):pass
            def parse_non_stream(self,text):return '',text
        for boundary in [64,128,256,512,1024,8192]:
            calls=[]
            async def physical(client,path,payload,audit):
                p=payload['sampling_params'];calls.append((audit['phase'],p))
                ids=([43]*p['max_new_tokens'] if len(calls)==1 else
                     [43,core.THINK_END] if len(calls)==2 else [44,core.EOS[0]])
                return dict(meta_info=dict(prompt_tokens=len(payload['input_ids']),completion_tokens=len(ids),
                    cached_tokens=0,output_token_logprobs=[[0,t,None] for t in ids],
                    finish_reason=dict(type='length' if len(calls)==1 else 'stop')))
            with patch.object(core,'TOKENIZER',Tokenizer()),patch.object(core,'ReasoningParser',Parser), \
                 patch.object(core,'physical',physical),patch.object(core,'emit'), \
                 patch.object(core,'tool_error',return_value=[]):
                out=await core.manager(None,dict(messages=[dict(role='user',content='Continue')],max_tokens=10000),
                    'thought05',dict(sampling_policy='method_explore_first',
                        sampling_policy_overrides=dict(length_boundary=boundary),random_draw=.9))
            assert [phase for phase,_ in calls]==['short_thought','long_thought','action']
            assert calls[0][1]['max_new_tokens']==boundary
            assert out['usage']['completion_tokens']==boundary+4
    asyncio.run(exercise())


def test_terminal_adapter_switches_at_every_grid_boundary_and_preserves_action():
    from power_agent.tb21_registered_sampling_round335 import RegisteredTerminalLLM
    from power_agent.code_recipe_sampling_round157 import CodeRecipeLLM
    async def exercise():
        for boundary in [64,128,256,512,1024,8192]:
            llm=object.__new__(RegisteredTerminalLLM)
            llm.phase_existing_reply_ids=[];llm.max_tokens=80000;llm.stop_token_ids=[100];llm.phase_think_end_id=99
            llm.phase_records=[];llm.phase_emit=lambda r:None;llm.feedback_recovery=False
            llm.returned_budget=SimpleNamespace(allowance=lambda cap:cap)
            llm.registered_policy=policy_for('method_explore_first',dict(length_boundary=boundary));llm.registered_seed=111
            llm.registered_policy_name='method_explore_first';llm.registered_request_ordinal=0
            seen=[]
            async def native(self,prefix,cap,usage,temperature):
                seen.append((dict(self.recipe_parameters),cap))
                ids=[1]*cap if len(seen)==1 else [1,99] if len(seen)==2 else [2,100]
                return ids,[0.]*len(ids),[0.]*len(ids),len(seen)!=1
            with patch.object(CodeRecipeLLM,'_generate_suffix_at_temperature',native):
                ids,_,_,_=await llm._generate_suffix_at_temperature([42],10000,None,.6)
            assert len(ids)==boundary+4 and seen[0][1]==boundary
            assert [r['phase'] for r in llm.phase_records]==['short_thought','long_thought','action']
            assert [p['temperature'] for p,_ in seen]==[1.,1.2,1.]
    asyncio.run(exercise())
