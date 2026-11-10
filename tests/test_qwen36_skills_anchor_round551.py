from dataclasses import asdict
from power_agent import progress_sampling_round355 as sampling
from power_agent.main_experiment_components_round404 import install
install(sampling)
from power_agent.clawarena_progress_round371 import ClawProgress
from power_agent.skills_params_round509 import Adapter


def adapter():
    profile=asdict(sampling.RECIPES['typed_adaptive_stall'])
    profile.update(thought_temperature=.6,action_temperature=.6,thought_presence=0.,action_presence=0.)
    return Adapter(ClawProgress(profile),dict(thought_anchor=.6,action_anchor=.6,delta=.25,presence=.75,window=2,precision=.4))


def history(output,identifier):
    return [dict(role='user',content='test task'),dict(role='assistant',tool_calls=[dict(id=identifier,function=dict(name='Bash',arguments='{"command":"true"}'))]),dict(role='tool',tool_call_id=identifier,content=output)]


def test_nominal_sampling_matches_base_and_uses_one_generation():
    p=adapter().plan([dict(role='user',content='test task')])
    assert p['thought_parameters']==p['action_parameters']==dict(temperature=.6,presence_penalty=0.,top_p=.95,top_k=20)
    assert not p['split'] and not p['state']['active']


def test_error_changes_thought_without_changing_action_anchor():
    p=adapter().plan(history('Error: command failed with exit code 1','a'))
    assert p['state']['active'] and p['split']
    assert .6 < p['thought_parameters']['temperature'] < 1.
    assert p['thought_parameters']['presence_penalty'] > 0
    assert p['action_parameters']['temperature']==.6


def test_provider_retry_does_not_advance_window_and_clean_cycles_restore_base():
    a=adapter();h=history('Error: command failed with exit code 1','a');first=a.plan(h);again=a.plan(h)
    assert first['state']==again['state'] and not again['observed_new_public_cycle']
    a.plan(history('successful result one','b'));p=a.plan(history('successful result two','c'))
    assert not p['state']['active'] and not p['split']
    assert p['thought_parameters']['temperature']==.6 and p['thought_parameters']['presence_penalty']==0


def test_precision_error_changes_action_channel_only():
    p=adapter().plan(history('main.c:7: error: expected semicolon','a'))
    assert p['state']['active_error_kind']=='precision'
    assert p['thought_parameters']['temperature']==.6
    assert p['action_parameters']['temperature']==.4 and p['action_parameters']['presence_penalty']==0
