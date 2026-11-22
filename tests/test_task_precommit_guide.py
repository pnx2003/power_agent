import asyncio
import json
from types import SimpleNamespace

from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from power_agent.task_precommit_guide import TaskPrecommitGuide
from power_agent.practical_experience_mh import PracticalExperienceMH


def actor_fixture(content,finish='stop'):
    a=object.__new__(TaskPrecommitGuide)
    a._precommit_output_cap=10;a._precommit_timeout_sec=5.;a._sampling_seed=3
    a._precommit_returned_tokens=0;a._mh_finishing_reserve_tokens=8
    a.returned_budget=ReturnedTokenBudget(100);a._aux_responses=[];a.events=[]
    a._event=lambda kind,**kw:a.events.append((kind,kw));a.calls=[]
    async def post(url,**kwargs):
        a.calls.append((url,kwargs))
        return SimpleNamespace(raise_for_status=lambda:None,json=lambda:dict(
            choices=[dict(finish_reason=finish,message=dict(content=content))],
            usage=dict(completion_tokens=3,prompt_tokens=7)))
    a._llm=SimpleNamespace(api_base='http://local',model_name='openai/model',
        _client=SimpleNamespace(post=post))
    return a


def test_invalid_or_truncated_memo_is_charged_and_not_attached():
    for content,finish in [('not JSON','stop'),
            (json.dumps({'requirements':[{'task_quote':'Do not modify other files',
                'failure_to_avoid':'write','public_check':'read'}]}),'stop'),
            (json.dumps({'requirements':[{'task_quote':'Keep input unchanged',
                'failure_to_avoid':'write','public_check':'read'}]}),'length')]:
        a=actor_fixture(content,finish)
        assert asyncio.run(a._compile_precommit('Keep input unchanged'))==''
        assert a.returned_budget.used==a._precommit_returned_tokens==3
        assert a._aux_responses[0].usage.completion_tokens==3


def test_supported_memo_preserves_finishing_reserve_and_original_task_input():
    content=json.dumps({'requirements':[{'task_quote':'Keep input unchanged',
        'failure_to_avoid':'modify original fixture','public_check':'test a copy'}]})
    a=actor_fixture(content);a.returned_budget.used=85
    memo=asyncio.run(a._compile_precommit('Keep input unchanged'))
    assert 'Keep input unchanged' in memo and 'failure_to_avoid' not in memo and a.returned_budget.used==88
    url,kw=a.calls[0]
    assert url=='http://local/v1/chat/completions'
    assert kw['json']['max_tokens']==7 and kw['json']['messages'][1]['content']=='Keep input unchanged'


def test_only_literal_requirements_are_attached_even_if_compiler_adds_advice():
    content=json.dumps({'requirements':[
        {'task_quote':'Keep input unchanged','public_check':'invented check'},
        {'task_quote':'Output must be one line'}]})
    a=actor_fixture(content)
    memo=asyncio.run(a._compile_precommit('Keep input unchanged'))
    assert 'Keep input unchanged' in memo and 'invented check' not in memo
    assert 'one line' not in memo and a.returned_budget.used==3


def test_upfront_compiler_time_consumes_existing_actor_budget(monkeypatch):
    a=actor_fixture('');a._sampling_budget_sec=900.
    ticks=iter([10.,14.]);monkeypatch.setattr('power_agent.task_precommit_guide.time',
        SimpleNamespace(monotonic=lambda:next(ticks)))
    async def compile_memo(instruction):return ' supported memo'
    seen=[]
    async def run_actor(self,prompt,chat,instruction):
        seen.append((self._sampling_budget_sec,prompt,instruction));return 'finished'
    a._compile_precommit=compile_memo
    monkeypatch.setattr(PracticalExperienceMH,'_run_agent_loop',run_actor)
    assert asyncio.run(a._run_agent_loop('actor protocol',None,'original task'))=='finished'
    assert seen==[(896.,'actor protocol supported memo','original task')]
    assert a._sampling_budget_sec==900.
