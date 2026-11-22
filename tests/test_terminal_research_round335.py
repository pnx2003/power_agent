"""Frozen TerminalBench controls must preserve grades, budgets and stage semantics."""
import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from scripts.register_terminal_research_round335 import extend
from scripts.run_terminal_research_round335 import build_config, first_valid, valid_outcome
from power_agent.research_sampling_round326 import POLICIES
from power_agent.tb21_registered_sampling_round335 import RegisteredTerminalLLM
from power_agent.code_recipe_sampling_round157 import CodeRecipeLLM
from power_agent.hybrid_length_feedback_round295 import HybridSamplingLLM, stage_parameters


def test_registration_does_not_change_existing_jobs():
    root=Path('/cpfs01/pnx/power_agent/artifacts/research_supplement_round326_20261021')
    path=root/'plan_before_round335.json'
    before=json.loads((path if path.exists() else root/'plan.json').read_text())
    tasks=[f't{i:03d}' for i in range(89)]
    result=extend(before,tasks)
    assert len(result['jobs'])==75
    assert result['jobs'][:48]==before['jobs']
    jobs=result['jobs'][48:]
    assert sum(len(j['tasks']) for j in jobs)==1623
    assert len({j['id'] for j in result['jobs']})==75
    for policy in ['fixed_native','fixed_base','method','fixed_general','fixed_explore']:
        rows=[j for j in jobs if j['policy']==policy]
        assert {j['seed'] for j in rows}=={111,222,333}
        assert all(j['tasks']==tasks for j in rows)
    assert extend(result,tasks)==result


def test_valid_zero_and_graded_timeout_never_replaced_by_later_success(tmp_path):
    rows=[]
    for index,reward in enumerate([0,1]):
        p=tmp_path/f'outcome{index}.json'
        p.write_text(json.dumps(dict(phase='terminal',raw_reward=reward,actual_resources_verified=True,
            cleanup_complete=True,original_official_verifier=True,verifier_stdout_present=True,
            output_charge_verified=False,original_exception=dict(exception_type='AgentTimeoutError'))))
        rows.append(dict(task='task',outcome=str(p)))
    assert valid_outcome(Path(rows[0]['outcome'])) is not None
    assert first_valid(dict(rows=rows))['task']['outcome_data']['raw_reward']==0


def test_config_preserves_original_task_resources_and_caps():
    p=Path('/cpfs01/pnx/power_agent/artifacts/tb21_analysis_hybrid_missing_refill_round302_20261018.json')
    row=json.loads(p.read_text())['records'][0]
    template=json.loads(Path(row['configuration']).read_text())
    config=build_config(template,dict(policy='fixed_native',seed=333),row['task'],'http://local:18610/v1','fresh',Path('/tmp/fresh'))
    assert config['task']==template['task']
    assert config['environment']['kwargs']==template['environment']['kwargs']
    assert config['agent']['kwargs']['llm_kwargs']==template['agent']['kwargs']['llm_kwargs']
    assert config['agent']['kwargs']['sampling_seed']==333
    assert 'experiment_arm' not in config['agent']['kwargs']


def make_llm(policy,error=False):
    llm=object.__new__(RegisteredTerminalLLM)
    llm.phase_existing_reply_ids=[];llm.max_tokens=80000;llm.stop_token_ids=[100];llm.phase_think_end_id=99
    llm.phase_records=[];llm.phase_emit=lambda row:None;llm.feedback_recovery=error
    llm.returned_budget=SimpleNamespace(allowance=lambda cap:cap)
    llm.registered_policy=POLICIES[policy];llm.registered_policy_name=policy;llm.registered_seed=111
    llm.registered_request_ordinal=0
    return llm


def test_registered_method_preserves_historical_default_parameters():
    async def exercise():
        for error in [False,True]:
            llm=make_llm('method',error)
            calls=[]
            async def native(self,prefix,cap,usage,temperature):
                calls.append((dict(self.recipe_parameters),list(self.stop_token_ids),cap))
                ids=[1,99] if len(calls)==1 else [2,100]
                return ids,[0.]*len(ids),[0.]*len(ids),True
            with patch.object(CodeRecipeLLM,'_generate_suffix_at_temperature',native):
                ids,_,_,_=await llm._generate_suffix_at_temperature([42],24000,None,.6)
            assert ids==[1,99,2,100]
            assert len(calls)==2
            for index,(params,stops,cap) in enumerate(calls):
                expected=stage_parameters('hybrid_thought05',error,index==0,index*2)
                assert params['temperature']==expected['temperature']
                assert params['presence_penalty']==expected['presence_penalty']
            assert calls[0][2]==(24000 if error else 8192)
            assert calls[1][2]==23998
            assert llm.stop_token_ids==[100]
    asyncio.run(exercise())


def test_fixed_and_full_reply_controls_draw_once_without_forced_thought_end():
    async def exercise():
        for policy in ['fixed_native','fixed_base','fixed_general','fixed_explore','full_reply_recovery']:
            llm=make_llm(policy,True)
            calls=[]
            async def native(self,prefix,cap,usage,temperature):
                calls.append(list(self.stop_token_ids));ids=[1,99,2,100]
                return ids,[0.]*4,[0.]*4,True
            with patch.object(CodeRecipeLLM,'_generate_suffix_at_temperature',native):
                await llm._generate_suffix_at_temperature([42],24000,None,.6)
            assert calls==[[100]]
            if policy=='fixed_native':assert not llm.enable_code_recipe
    asyncio.run(exercise())


def test_native_request_seeds_are_actual_sampling_params():
    async def exercise():
        llm=make_llm('method')
        with patch.object(HybridSamplingLLM,'_post_generate',new=AsyncMock(side_effect=lambda p:p)):
            first=await llm._post_generate(dict(input_ids=[42],sampling_params=dict(sampling_seed=None)))
            second=await llm._post_generate(dict(input_ids=[42],sampling_params=dict(sampling_seed=None)))
        assert first['sampling_params']['sampling_seed']==111*1000003+1
        assert second['sampling_params']['sampling_seed']==111*1000003+2
    asyncio.run(exercise())


def test_terminal_summary_uses_task_success_mean(tmp_path):
    from scripts.summarize_research_supplement_round326 import job_values,score
    (tmp_path/'terminal_scores.json').write_text(json.dumps(dict(scores={'a':0,'b':1,'c':1})))
    values=job_values(tmp_path,dict(benchmark='terminalbench'))
    assert score(list(values.values()),'terminalbench')==2/3


def test_random_trigger_does_not_read_task_grades():
    from power_agent.research_sampling_round326 import recovery_for
    assert recovery_for(POLICIES['random_trigger'],False,.01)
    assert recovery_for(POLICIES['random_trigger'],True,.01)
    assert not recovery_for(POLICIES['random_trigger'],True,.99)
