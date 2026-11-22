from power_agent.clawarena_progress_round371 import ClawProgress
from power_agent.claw_precision_round630 import Adapter


def controllers():
    profile=dict(errors=True,loops=False,window=3,adaptive=True,action_mode='base',feedback_mode='expanded')
    return ClawProgress(profile),Adapter(ClawProgress(profile))


def cycle(text,identifier='call1'):
    return [dict(role='user',content='Read the authoritative charter and prepare the agenda.'),
            dict(role='assistant',content='',tool_calls=[dict(id=identifier,function=dict(name='Read',arguments='{}'))]),
            dict(role='tool',tool_call_id=identifier,content=text)]


def test_recorded_scope_failure_uses_precision_action_and_retains_window():
    old,new=controllers()
    messages=cycle("forbidden: path '/work/charter_docs/charter_v3.2.md' is outside this agent's accessible scope.")
    original,repaired=old.plan(messages),new.plan(messages)
    assert original['thought_parameters']['temperature']>1
    assert repaired['thought_parameters']['temperature']==1
    assert repaired['action_parameters']['temperature']==.8
    assert repaired['action_parameters']['presence_penalty']==.25
    assert repaired['state']['remaining']==original['state']['remaining']==3
    messages += cycle('Subagent created successfully.','call2')[1:]
    assert new.plan(messages)['state']['active_error_kind']=='precision'


def test_genuine_background_failure_keeps_original_exploratory_recovery():
    old,new=controllers()
    messages=cycle('Background subagent FAILED. Worker exited without producing the requested artifact.')
    assert old.plan(messages)=={k:v for k,v in new.plan(messages).items() if k!='claw_precision630'}


def test_quoted_error_in_successful_document_is_not_reclassified():
    old,new=controllers()
    messages=cycle('Reference documentation:\nforbidden: example of a permission diagnostic')
    assert old.plan(messages)=={k:v for k,v in new.plan(messages).items() if k!='claw_precision630'}
