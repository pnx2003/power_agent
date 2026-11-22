import asyncio
from types import SimpleNamespace
from contextlib import asynccontextmanager
from unittest.mock import patch

from power_agent.stall_baselines_round379 import StallBaselineController,judge,terminal_judge,RECIPES
from power_agent.progress_sampling_round355 import ProgressController


def test_window_excludes_old_successful_rechecks():
    c=StallBaselineController('baseline_recent_window5')
    c.observe(False,['check'],'same')
    for i in range(5):c.observe(False,[f'other{i}'],f'new{i}')
    assert not c.observe(False,['check'],'same')['repeated_action_output']


def test_changed_test_counts_remain_new_information():
    c=StallBaselineController('baseline_normalized_cycle5')
    c.observe(False,['pytest'],'3 failed, 2 passed')
    r=c.observe(False,['pytest'],'1 failed, 4 passed')
    assert r['new_information'] and not r['repeated_action_output']


def test_volatile_timestamps_do_not_hide_repetition():
    c=StallBaselineController('baseline_normalized_cycle5')
    c.observe(False,['cat  x'],'2026-10-25T01:02:03Z same')
    r=c.observe(False,['cat x'],'2026-10-25T01:02:09Z same')
    assert r['repeated_action_output'] and r['active_error_kind']=='loop'


def test_back_and_forth_cycle_is_detected():
    c=StallBaselineController('baseline_normalized_cycle5')
    for action,out in [('A','one'),('B','two'),('A','one'),('B','two')]:r=c.observe(False,[action],out)
    assert r['cycle_detected']


def test_judge_none_does_not_accept_heuristic_loop():
    c=StallBaselineController('baseline_sentry_gate5')
    c.observe(False,['poll'],'same');c.observe(False,['poll'],'same')
    assert c.needs_judge and not c.last['active']
    c.accept_judgment(dict(kind='none',evidence='expected monitoring'))
    assert not c.last['active'] and not c.needs_judge


def test_judge_requires_evidence_and_overexploration_cools():
    c=StallBaselineController('baseline_sentry_gate5')
    c.observe(False,['search'],'found solution')
    c.accept_judgment(dict(kind='over_exploration',evidence=''))
    assert not c.last['judge_valid'] and not c.last['active']
    c.accept_judgment(dict(kind='over_exploration',evidence='the required item is visible but broad searches continue'))
    assert c.parameters(True)[0]['temperature']==.8
    assert c.parameters(False)[0]['temperature']==.8


def test_invalid_json_has_no_detector_intervention_and_usage_is_retained():
    c=StallBaselineController('baseline_sentry_gate5')
    c.observe(False,['poll'],'same');c.observe(False,['poll'],'same')
    async def call(body):
        assert body['temperature']==0 and body['max_tokens']==384
        return dict(choices=[dict(message=dict(content='not JSON'))],usage=dict(completion_tokens=3))
    record=asyncio.run(judge(c,'public task',call))
    assert not c.last['judge_valid'] and not c.last['active']
    assert record['usage']['completion_tokens']==3


def test_terminal_detector_charges_every_returned_token():
    c=StallBaselineController('baseline_sentry_gate5')
    c.observe(False,['check'],'same');c.observe(False,['check'],'same')
    class Budget:
        used=0
        def allowance(self,n):return n
        def charge(self,n):self.used+=n
    class Response:
        def raise_for_status(self):pass
        def json(self):return dict(choices=[dict(message=dict(content='{"kind":"none","evidence":"new information"}'))],usage=dict(completion_tokens=2))
    async def post(url,json,timeout):
        assert url.endswith('/v1/chat/completions') and json['max_tokens']==384
        assert json['chat_template_kwargs']['enable_thinking'] is False
        return Response()
    @asynccontextmanager
    async def slot(*args):yield
    llm=SimpleNamespace(progress_controller=c,returned_budget=Budget(),api_base='http://localhost:1',
                        model_name='Qwen/Qwen3.5-35B-A3B',_client=SimpleNamespace(post=post))
    records=[]
    agent=SimpleNamespace(_llm=llm,_stall_objective='task',_event=lambda event,**record:records.append(record))
    with patch('power_agent.native_request_slots_round348.native_request_slot',slot):
        asyncio.run(terminal_judge(agent))
    assert llm.returned_budget.used==2 and records[0]['usage']['completion_tokens']==2


def test_original_recipe_and_controller_unchanged():
    assert RECIPES['typed_adaptive_stall'].feedback_mode=='typed'
    c=ProgressController('typed_adaptive_stall')
    c.observe(False,['same'],'same');c.observe(False,['same'],'same')
    assert c.last['active_error_kind']=='loop'
    assert c.parameters(True)[0]['temperature']>1.
