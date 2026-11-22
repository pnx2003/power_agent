import asyncio
import json
from pathlib import Path
import time
from types import SimpleNamespace

import pytest
from harbor.llms.base import LLMResponse
from harbor.llms.chat import Chat
from harbor.models.metric import UsageInfo

from power_agent.public_trajectory_tts import PublicTrajectoryTTS, parse_audit
from power_agent.public_trajectory_selection import select_public_task
from scripts.run_tb21_v72_public_trajectory_tts import build_config, pilot_tasks


def prepared(tmp_path, model):
    a=object.__new__(PublicTrajectoryTTS)
    a.logs_dir=tmp_path; a._candidate_id='0'; a._executable_audit=True
    a._max_public_audits=6; a._audit_max_tokens=16384; a._audit_token_budget=98304
    a._audit_timeout=30; a._audit_calls=0; a._audit_tokens=0; a._public_audits=[]
    a._sampling_deadline=time.monotonic()+1000; a._trajectory_steps=[]
    a._api_request_times=[]; a._llm=model; a._completion_accepted=False
    a._pending_audit_commands=False; a._executed_audit_batches=0
    return a


def test_real_budgeted_completion_requires_executed_audit_evidence(tmp_path, monkeypatch):
    from power_agent.budgeted_terminus import BudgetedTerminus2
    async def actor(self,*args,**kw):
        return [],True,'','done','done',LLMResponse(content='{"task_complete":true}')
    monkeypatch.setattr(BudgetedTerminus2,'_handle_llm_interaction',actor)
    class Model:
        async def call(self,**kw):
            return LLMResponse(content=json.dumps(dict(accept=True,concerns=[],commands=[],reason='looks fine')),
                usage=UsageInfo(prompt_tokens=20,completion_tokens=10,cache_tokens=0,cost_usd=0))
    m=Model(); a=prepared(tmp_path,m); chat=Chat(m)
    result=asyncio.run(a._handle_llm_interaction(chat,'done','public task'))
    assert result[1] is False
    assert a._completion_accepted is False
    a._executed_audit_batches=1
    result=asyncio.run(a._handle_llm_interaction(chat,'done','public task'))
    assert result[1] is True
    assert chat.total_output_tokens==20


def test_auditor_runs_checks_before_accepting_predicted_outcomes(tmp_path, monkeypatch):
    from power_agent.budgeted_terminus import BudgetedTerminus2
    async def actor(self,*args,**kw):
        return [],True,'','done','done',LLMResponse(content='{"task_complete":true}')
    monkeypatch.setattr(BudgetedTerminus2,'_handle_llm_interaction',actor)
    class Model:
        async def call(self,**kw):
            return LLMResponse(content=json.dumps(dict(accept=True,concerns=[],
                commands=[dict(keystrokes='python /tmp/check.py\n',duration=1)],reason='run this')),
                usage=UsageInfo(prompt_tokens=20,completion_tokens=10,cache_tokens=0,cost_usd=0))
    m=Model(); a=prepared(tmp_path,m)
    result=asyncio.run(a._handle_llm_interaction(Chat(m),'done','public task'))
    assert result[1] is False
    assert result[0][0].keystrokes=='python /tmp/check.py\n'
    assert a._pending_audit_commands is True


def test_returned_malformed_audit_usage_is_charged(tmp_path):
    class Model:
        async def call(self,**kw):
            return LLMResponse(content='invalid JSON', usage=UsageInfo(
                prompt_tokens=50,completion_tokens=40,cache_tokens=10,cost_usd=0))
    m=Model();a=prepared(tmp_path,m);chat=Chat(m)
    with pytest.raises(ValueError):asyncio.run(a._audit(chat,'task','claim'))
    assert chat.total_output_tokens==40 and a._audit_tokens==40 and a._audit_calls==1


def test_audit_request_is_capped_by_remaining_tokens(tmp_path):
    class Model:
        async def call(self,**kw):
            assert kw['max_tokens']==600
            return LLMResponse(content=json.dumps(dict(accept=False,concerns=[],commands=[])),
                usage=UsageInfo(prompt_tokens=50,completion_tokens=100,cache_tokens=0,cost_usd=0))
    m=Model();a=prepared(tmp_path,m);a._audit_tokens=97704
    asyncio.run(a._audit(Chat(m),'task','claim'))
    a._audit_tokens=98000
    assert asyncio.run(a._audit(Chat(m),'task','claim')) is None


def test_actor_final_commands_are_executed_before_review(tmp_path, monkeypatch):
    from power_agent.budgeted_terminus import BudgetedTerminus2
    async def actor(self,*args,**kw):
        return [SimpleNamespace(keystrokes='write solution\n')],True,'','','',LLMResponse(content='done')
    monkeypatch.setattr(BudgetedTerminus2,'_handle_llm_interaction',actor)
    a=prepared(tmp_path,None)
    result=asyncio.run(a._handle_llm_interaction(None,'done','task'))
    assert result[1] is False and a._audit_calls==0


def test_public_selection_ignores_poisoned_rewards_and_freezes_choice(tmp_path, monkeypatch):
    import power_agent.public_trajectory_selection as selection
    entries=[]
    for i in range(4):
        root=tmp_path/f'trial{i}';(root/'agent').mkdir(parents=True)
        path=root/'agent/public_candidate.json'
        path.write_text(json.dumps(dict(candidate_id=str(i),task='public task',executed_steps=[])))
        (root/'result.json').write_text('POISONED REWARD MUST NOT BE READ')
        entries.append(dict(candidate_id=str(i),trial_name=f'trial{i}',public_export=str(path)))
    orders=[]
    async def judge(client,api,model,candidates,seed):
        orders.append([c['candidate_id'] for c in candidates])
        chosen=['1','2','1'][len(orders)-1]
        return dict(decision=dict(selected_candidate=chosen), usage=dict(completion_tokens=10))
    monkeypatch.setattr(selection,'judge_public_candidates',judge)
    out=tmp_path/'selection.json'
    result=asyncio.run(select_public_task(entries,'http://test/v1','test',out))
    assert result['selected_trial']=='trial1' and result['selection_output_tokens']==30
    assert orders==[['0','1','2','3'],['3','2','1','0'],['1','2']]
    assert result['hidden_rewards_used'] is False
    assert asyncio.run(select_public_task(entries,'http://test/v1','test',out))==result
    assert len(orders)==3


def test_ready_selection_waits_for_all_attempts(tmp_path):
    entries=[dict(candidate_id='0',trial_name='trial',public_export=str(tmp_path/'absent.json'))]
    assert asyncio.run(select_public_task(entries,'http://unused/v1','test',tmp_path/'out.json')) is None


def test_four_whole_agents_preserve_full2_reply_size_and_unique_seeds(tmp_path):
    config=build_config('verified-bon4',tasks=['filter-js-from-html'])
    assert len(config.agents)==4 and config.n_attempts==1
    assert {a.kwargs['llm_kwargs']['max_tokens'] for a in config.agents}=={80000}
    assert len({a.kwargs['llm_call_kwargs']['seed'] for a in config.agents})==4
    assert len(pilot_tasks())==16 and len(set(pilot_tasks()))==16
    actor=PublicTrajectoryTTS(logs_dir=tmp_path,**config.agents[0].kwargs,
                              model_name=config.agents[0].model_name)
    assert actor._llm.__class__.__name__=='LiteLLM'
    assert actor._llm.get_model_context_limit()==180000
    assert actor._llm.get_model_output_limit()==80000


def test_usage_tracker_captures_length_truncated_calls(tmp_path, monkeypatch):
    import litellm
    from harbor.llms.base import OutputLengthExceededError
    async def returned_length(**kwargs):
        return litellm.ModelResponse(model='Qwen/Qwen3.6-35B-A3B',
            choices=[dict(message=dict(role='assistant',content='unfinished'),finish_reason='length')],
            usage=dict(prompt_tokens=50,completion_tokens=80,total_tokens=130))
    monkeypatch.setattr(litellm,'acompletion',returned_length)
    config=build_config('bon4',tasks=['filter-js-from-html'])
    a=PublicTrajectoryTTS(logs_dir=tmp_path,**config.agents[0].kwargs,
                         model_name=config.agents[0].model_name)
    with pytest.raises(OutputLengthExceededError):asyncio.run(a._llm.call('test'))
    assert len(a._returned_usage)==1 and a._returned_usage[0].completion_tokens==80


def test_truncated_review_is_charged_and_cannot_accept(tmp_path):
    from harbor.llms.base import OutputLengthExceededError
    class Model:
        async def call(self,**kw):
            raise OutputLengthExceededError('length',truncated_response='{"accept":true}')
    m=Model();a=prepared(tmp_path,m);chat=Chat(m)
    a._returned_usage=[UsageInfo(prompt_tokens=50,completion_tokens=16384,cache_tokens=0,cost_usd=0)]
    with pytest.raises(ValueError,match='truncated'):asyncio.run(a._audit(chat,'task','claim'))
    assert a._audit_tokens==16384 and chat.total_output_tokens==16384


def test_code_fenced_public_audit_is_supported():
    assert parse_audit('```json\n{"accept":false,"concerns":[],"commands":[]}\n```')['accept'] is False


def test_malformed_review_preserves_observed_fault_without_executing_commands():
    result=parse_audit('{"accept":false,"concerns":["values were guessed"],"commands":[{"keystrokes":"broken"],"reason":"x"}')
    assert result['accept'] is False and result['concerns']==['values were guessed'] and result['commands']==[]
    with pytest.raises(ValueError):parse_audit('{"accept":true,"concerns":[],"commands":[{"keystrokes":"broken"],"reason":"x"}')


def test_reviewer_fault_report_goes_to_actor_instead_of_overwriting_artifact(tmp_path, monkeypatch):
    from power_agent.budgeted_terminus import BudgetedTerminus2
    async def actor(self,*args,**kw):
        return [],True,'','','',LLMResponse(content='done')
    monkeypatch.setattr(BudgetedTerminus2,'_handle_llm_interaction',actor)
    class Model:
        async def call(self,**kw):
            return LLMResponse(content=json.dumps(dict(accept=False,concerns=['wrong coefficient mapping'],
                commands=[dict(keystrokes='overwrite artifact\n',duration=1)])),
                usage=UsageInfo(prompt_tokens=20,completion_tokens=10,cache_tokens=0,cost_usd=0))
    m=Model();a=prepared(tmp_path,m)
    commands,complete,feedback,*_=asyncio.run(a._handle_llm_interaction(Chat(m),'done','task'))
    assert commands==[] and complete is False and 'wrong coefficient mapping' in feedback


def test_new_actor_action_invalidates_earlier_completion_review(tmp_path, monkeypatch):
    from power_agent.budgeted_terminus import BudgetedTerminus2
    async def actor(self,*args,**kw):
        return [SimpleNamespace(keystrokes='edit artifact\n')],False,'','','',LLMResponse(content='edit')
    monkeypatch.setattr(BudgetedTerminus2,'_handle_llm_interaction',actor)
    a=prepared(tmp_path,None);a._completion_accepted=True;a._executed_audit_batches=1
    asyncio.run(a._handle_llm_interaction(None,'done','task'))
    assert a._completion_accepted is False and a._executed_audit_batches==0
