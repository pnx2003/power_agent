import asyncio
import json
import math
import random
import time
from types import SimpleNamespace

import pytest
from harbor.llms.base import LLMResponse
from harbor.llms.chat import Chat
from harbor.models.metric import UsageInfo

from power_agent.action_pool_power import (
    ActionPoolPower, NativeT1ActionLLM, bounded_rank_weights, grounded_evidence_multipliers,
)
from power_agent.sampling_cost import DecodeLedger
from scripts.run_tb21_v71_action_pool_power import build_config


def response(text, tokens=100):
    return LLMResponse(content=text, usage=UsageInfo(prompt_tokens=50,
                       completion_tokens=tokens, cache_tokens=10, cost_usd=0.),
                       completion_token_ids=[1]*tokens, logprobs=[-.5]*tokens,
                       extra={'generation_status': 'complete'})


def test_rank_gain_does_not_collapse_on_huge_likelihood_gaps():
    a = bounded_rank_weights([-1e9, -5., -1.])
    b = bounded_rank_weights([-3., -2., -1.])
    assert a == pytest.approx(b)
    assert max(a) / min(a) <= math.e
    assert bounded_rank_weights([-2., -2.]) == pytest.approx([math.e, math.e])


def test_only_quotes_from_task_and_observation_can_tilt_evidence():
    task = 'Use columns in the requested order: source,target.'
    observed = 'Observed header: target,source,extra'
    item = dict(preferred_candidate=1, contradicted_completion_candidates=[0],
                task_requirement_id=0, terminal_observation_id=0)
    assert grounded_evidence_multipliers(item, [0, 1], [task], [observed]) == {0:.25, 1:3.}
    assert item['task_quote'] == task and item['evidence_quote'] == observed
    assert grounded_evidence_multipliers(item, [0], [task], []) == {0:1.}
    assert grounded_evidence_multipliers(dict(item, task_requirement_id=123),
                                        [0], [task], [observed]) == {0:1.}


def prepared_agent(tmp_path, model, pool_size=3):
    from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser
    a = object.__new__(ActionPoolPower)
    a._parser = TerminusJSONPlainParser()
    a._llm = model
    a._pool_size = pool_size
    a._rank_beta = 1.
    a._public_evidence = False
    a._ledger = DecodeLedger(3, proposal_token_limit=65536)
    a._sampling_deadline = time.monotonic() + 1000
    a._sampling_budget_sec = 1000
    a._proposal_fraction = .2
    a._optional_seconds = 0.
    a._candidate_timeout = 5
    a._critic_max_tokens = 2048
    a._critic_calls = 0
    a._sampling_seed = 71
    a._rng = random.Random(71)
    a._pending_completion = False
    a._n_episodes = 1
    a._api_request_times = []
    a.logs_dir = tmp_path
    return a


def test_pool_charges_discarded_draws_and_keeps_one_frozen_history(tmp_path):
    class Model:
        max_tokens = 16384
        def __init__(self): self.histories = []
        async def call(self, prompt, message_history, **kw):
            self.histories.append(list(message_history))
            assert kw['max_new_tokens'] <= (16384 if len(self.histories)==1 else 1500)
            return response(json.dumps(dict(analysis='inspect', plan='inspect',
                commands=[dict(keystrokes=f'echo {len(self.histories)}\n', duration=1)])), 500)
    m=Model();a=prepared_agent(tmp_path,m)
    chat=Chat(m);chat.messages.append(dict(role='system',content='frozen'))
    r=asyncio.run(a._query_llm(chat,'observation','task'))
    assert m.histories == [[dict(role='system',content='frozen')]] * 3
    assert len(chat.messages) == 3
    assert chat.messages[-1]['content'] == r.content
    assert chat.total_output_tokens == 1500
    assert a._ledger.incumbent_tokens == 500
    assert a._ledger.proposal_tokens == 1000
    events=[json.loads(x) for x in (tmp_path/'action_pool_events.jsonl').read_text().splitlines()]
    assert events[-1]['effective_sample_size'] == pytest.approx(3.)


def test_decode_credit_limits_request_before_generation(tmp_path):
    class Model:
        max_tokens=16384
        async def call(self,prompt,message_history,**kw):
            return response(json.dumps(dict(analysis='x',plan='x',
                commands=[dict(keystrokes='pwd\n',duration=1)])), 100)
    m=Model();a=prepared_agent(tmp_path,m)
    chat=Chat(m);asyncio.run(a._query_llm(chat,'observation'))
    assert chat.total_output_tokens == 100  # 300 credit < minimum useful draw of 512


def test_primary_budget_expiry_keeps_live_artifacts_without_infrastructure_error(tmp_path):
    from power_agent.artifact_mcmc_power import SamplingBudgetExhausted
    class Model:
        max_tokens=16384
        async def call(self,*args,**kwargs):await asyncio.sleep(.05)
    m=Model();a=prepared_agent(tmp_path,m)
    a._sampling_deadline=time.monotonic()+.01
    with pytest.raises(SamplingBudgetExhausted):
        asyncio.run(a._draw(Chat(m),'observation',0,16384,True))


def test_confirmed_completion_does_not_resample(tmp_path):
    class Model:
        max_tokens=16384
        async def call(self,*args,**kw):
            return response(json.dumps(dict(analysis='verified',plan='done',commands=[],
                                             task_complete=True)), 200)
    m=Model();a=prepared_agent(tmp_path,m);a._pending_completion=True
    chat=Chat(m);asyncio.run(a._query_llm(chat,'confirmation'))
    assert chat.total_output_tokens == 200
    assert a._ledger.proposal_tokens == 0


def test_invalid_candidate_is_charged_but_never_selected(tmp_path):
    class Model:
        max_tokens=16384
        def __init__(self):self.calls=0
        async def call(self,*args,**kw):
            self.calls+=1
            return response(json.dumps(dict(analysis='inspect',plan='inspect',
                commands=[dict(keystrokes='pwd\n',duration=1)])) if self.calls==1
                else 'not valid action JSON', 500)
    m=Model();a=prepared_agent(tmp_path,m);chat=Chat(m)
    r=asyncio.run(a._query_llm(chat,'observation'))
    assert 'pwd' in r.content
    assert chat.total_output_tokens == 1500


def test_t1_backend_does_not_echo_rescore_and_fits_same_prompt_allowance():
    a=object.__new__(NativeT1ActionLLM)
    a.max_tokens=16384;a.max_input_tokens=20000;a._rng=random.Random(1)
    a.tokenizer=SimpleNamespace(encode=lambda *args,**kw:SimpleNamespace(ids=[1]*4000),
        decode=lambda *args,**kw:'{"analysis":"ok","plan":"inspect","commands":[{"keystrokes":"pwd\\n","duration":1}]}')
    a.model_name='test'
    requests=[]
    async def generate(ids, limit, usage, temperature):
        requests.append((len(ids),limit,temperature))
        usage.prompt_tokens=len(ids);usage.completion_tokens=2
        return [2,3],[-.5,-.7],None,True
    a._generate_suffix_at_temperature=generate
    r=asyncio.run(a.call('prompt',max_new_tokens=512))
    assert requests == [(3615,512,1.)]
    assert r.extra['base_score_requests'] == 0
    assert r.extra['dual_logprobs']['base_logprobs'] == r.logprobs


def test_critic_usage_is_charged_and_grounded_completion_is_flagged(tmp_path):
    task='Requested interface: write source,target columns.'
    output='Observed file header: target,source,extra'
    class Model:
        max_tokens=16384
        model_name='test'
        api_base='http://test'
        async def call(self,*args,**kwargs):
            return response(json.dumps(dict(analysis='done',plan='done',commands=[],
                                             task_complete=True)),1000)
        async def post(self,*args,**kwargs):
            class Result:
                def raise_for_status(self):pass
                def json(self):
                    decision=dict(preferred_candidate=None,contradicted_completion_candidates=[0],
                                  task_requirement_id=0,terminal_observation_id=0,
                                  reason='wrong columns')
                    return dict(choices=[dict(message=dict(content=json.dumps(decision)))],
                                usage=dict(prompt_tokens=90,completion_tokens=100,
                                           prompt_tokens_details=dict(cached_tokens=20)))
            return Result()
    m=Model();m._client=m;a=prepared_agent(tmp_path,m,pool_size=1)
    a._public_evidence=True;a._n_episodes=2
    chat=Chat(m)
    chat.messages.extend([dict(role='user',content='original task'),
                          dict(role='assistant',content='prior action')])
    r=asyncio.run(a._query_llm(chat,output,task))
    assert chat.total_output_tokens == 1100
    assert chat.total_input_tokens == 140
    assert chat.total_cache_tokens == 30
    assert a._ledger.proposal_tokens == 100
    assert r.extra['public_completion_contradicted'] is True


def test_pilot_health_uses_mechanics_without_reward(tmp_path):
    from scripts.queue_v71_action_pool import pilot_health
    for i in range(8):
        p=tmp_path/f'task-{i}'
        (p/'agent').mkdir(parents=True)
        (p/'result.json').write_text(json.dumps(dict(task_name=f'task-{i}',
            verifier_result=dict(rewards=dict(reward=0.)), exception_info=None),indent=4))
        (p/'agent/action_pool_events.jsonl').write_text(json.dumps(dict(
            event='action_selected',incumbent_generated_tokens=100,
            proposal_generated_tokens=300))+'\n')
    assert pilot_health(tmp_path)['ok'] is True
    p=tmp_path/'task-0/agent/action_pool_events.jsonl'
    p.write_text(json.dumps(dict(event='action_selected',incumbent_generated_tokens=100,
                                proposal_generated_tokens=301))+'\n')
    assert pilot_health(tmp_path)['ok'] is False


def test_queue_recognizes_job_started_via_config_plan(tmp_path):
    from scripts.queue_v71_action_pool import command_matches_job
    p=tmp_path/'plan.json';p.write_text(json.dumps(dict(job_name='actual-job')))
    cmd='python\0-m\0scripts.run_tb21_v68_budgeted_token_mh\0--config-plan\0'+str(p)+'\0--run\0'
    assert command_matches_job(cmd,'actual-job') is True
    assert command_matches_job(cmd,'another-job') is False


@pytest.mark.parametrize('arm',['power','evidence'])
def test_runner_builds_actual_agent_with_decode_and_state_contract(arm,tmp_path,monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY','unused-test-key')
    c=build_config(arm)
    a=ActionPoolPower(model_name=c.agents[0].model_name, logs_dir=tmp_path,
                      **c.agents[0].kwargs)
    assert a._llm.sglang_dual_logprobs is False
    assert a._llm.proposal_temperature == 1.
    assert a._proposal_multiplier == 3
    assert a._llm.max_tokens == 16384
    assert a._public_evidence == (arm=='evidence')
    assert c.n_concurrent_trials == 8
