import asyncio
from dataclasses import asdict
from unittest.mock import patch

import pytest

from power_agent.phase_profile_round367 import phase_plan
from power_agent.progress_sampling_round355 import RECIPES


def test_phase_profile_preserves_thought_exploration_and_changes_only_action_presence():
    profile=asdict(RECIPES['action_presence0'])
    thought=phase_plan(profile,True,100)
    action=phase_plan(profile,False,80)
    assert thought[0]==dict(temperature=1.,presence_penalty=.5,top_p=.95,top_k=20)
    assert action[0]==dict(temperature=1.,presence_penalty=0.,top_p=.95,top_k=20)
    assert thought[2:]==(100,True) and action[2:]==(80,False)


def test_unsupported_feedback_profiles_are_rejected_instead_of_silently_ignored():
    with pytest.raises(ValueError,match='feedback-free'):
        phase_plan(asdict(RECIPES['typed_precision08']),True,100)


def test_gateway_natural_phase_boundary_and_output_budget():
    from scripts import clawarena_paired_proxy_round307 as core
    calls=[]
    class Tokenizer:
        def apply_chat_template(self,*a,**k):return [7]*10
        def decode(self,*a,**k):return 'done'
    class Parser:
        def __init__(self,**k):pass
        def parse_non_stream(self,text):return '',text
    async def physical(client,path,payload,audit):
        calls.append(payload)
        ids=[8,core.THINK_END] if len(calls)==1 else [9,core.EOS[0]]
        return dict(meta_info=dict(prompt_tokens=len(payload['input_ids']),completion_tokens=len(ids),
            cached_tokens=0,output_token_logprobs=[[0,x,None] for x in ids],finish_reason=dict(type='stop')))
    async def run():
        with patch.object(core,'TOKENIZER',Tokenizer()),patch.object(core,'ReasoningParser',Parser), \
                patch.object(core,'physical',physical),patch.object(core,'emit'),patch.object(core,'tool_error',return_value=['public error']):
            return await core.manager(None,dict(messages=[dict(role='user',content='Continue')],max_tokens=100),
                'thought05',dict(phase_profile=asdict(RECIPES['action_presence0']),native_seed=11))
    result=asyncio.run(run())
    assert len(calls)==2
    assert [p['sampling_params']['presence_penalty'] for p in calls]==[.5,0.]
    assert [p['sampling_params']['max_new_tokens'] for p in calls]==[100,98]
    assert calls[1]['input_ids']==[7]*10+[8,core.THINK_END]
    assert result['usage']['completion_tokens']==4


def test_paper_sms_weights_rounds_and_scenarios_at_their_correct_levels():
    from scripts.explore_clawarena_phases_round367 import aggregate
    # Round success is micro-averaged; management quality is scenario-averaged.
    result=aggregate([dict(passed=1,rounds=2,mqs=.8),dict(passed=3,rounds=6,mqs=.4)])
    assert result['tcr']==.5
    assert result['mqs']==pytest.approx(.6)
    assert result['sms']==pytest.approx(.3)


def test_first_complete_scenario_is_kept_even_if_later_attempt_has_higher_score(tmp_path):
    import json
    from scripts.explore_clawarena_phases_round367 import selected_metadata
    for name,finished,rounds in [('first',1,[dict(id='q1',passed=False)]),
                                  ('later',2,[dict(id='q1',passed=True)]),
                                  ('incomplete',0,[])]:
        folder=tmp_path/'runs'/name
        folder.mkdir(parents=True)
        (folder/'metadata.json').write_text(json.dumps(dict(scenario_id='scene',finished_at=finished,rounds=rounds)))
    chosen=selected_metadata(tmp_path,'scene',['q1'])
    assert chosen[1].parent.name=='first'
    assert chosen[2]['rounds'][0]['passed'] is False


def test_transport_failures_are_distinguished_from_model_tool_mistakes(tmp_path):
    import json
    from scripts.explore_clawarena_phases_round367 import infrastructure_failures
    rows=[dict(status=200),dict(status=400),dict(status=None),dict(status=503)]
    (tmp_path/'physical_calls.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    assert [r['status'] for r in infrastructure_failures(tmp_path)]==[None,503]


def test_static_controls_do_not_split_or_change_parameters_at_the_thought_boundary():
    for name in ('fixed_t100_p025','fixed_t080_p050'):
        recipe=asdict(RECIPES[name])
        thought=phase_plan(recipe,True,100)
        action=phase_plan(recipe,False,80)
        assert thought[0]==action[0]
        assert thought[-1] is False


def test_adding_static_controls_preserves_existing_worker_and_valid_grade(tmp_path):
    import json
    from scripts import explore_clawarena_phases_round367 as experiment
    retained=dict(id='retained',phase='running',worker_pid=123,attempts=[dict(pid=123)])
    plan=dict(profiles=[dict(name=name) for name in experiment.PROFILES[:7]],
              all_tasks=['scene1','scene2'],cases=[retained])
    (tmp_path/'plan.json').write_text(json.dumps(plan))
    (tmp_path/'selected.json').write_text('{"valid":true,"passed":0}')
    with patch.object(experiment,'R',tmp_path):
        after=experiment.prepare()
    assert after['cases'][0]==retained
    assert len(after['profiles'])==len(experiment.PROFILES)
    assert len(after['cases'])==1+2*(len(experiment.PROFILES)-7)
    assert json.loads((tmp_path/'selected.json').read_text())==dict(valid=True,passed=0)
