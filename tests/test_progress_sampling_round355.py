import asyncio


import json


from types import SimpleNamespace


from unittest.mock import patch


import pytest


from power_agent.chat_template_ids_round355 import chat_template_ids


from power_agent.progress_sampling_round355 import ProgressController, RECIPES, failure_kind


@pytest.mark.parametrize('name', list(RECIPES)[:16])
def test_all_candidates_start_at_strong_fixed_control(name):
    controller = ProgressController(name)
    for thinking in [True, False]:
        params, stage = controller.parameters(thinking)
        assert params == dict(temperature=1., presence_penalty=.5, top_p=.95, top_k=20)
        assert stage == 'fixed_explore'


def test_persistent_recovery_expires_and_repeated_successful_outputs_are_separate():
    c = ProgressController('sticky_error')
    c.observe(True, ['python broken.py'], 'ValueError: bad')
    assert c.remaining == 2
    c.observe(False, ['python fixed.py'], 'ok')
    assert c.remaining == 1
    c.observe(False, ['python fixed.py'], 'ok')
    assert c.remaining == 0  # A repeated action/output does not trigger error-only control.
    assert c.parameters(True)[0]['temperature'] == 1.


def test_loop_recovery_requires_same_command_and_output_and_ignores_empty_polling():
    c = ProgressController('loop_escape')
    c.observe(False, [], '')
    c.observe(False, [], '')
    assert c.remaining == 0
    c.observe(False, ['cat x'], 'one')
    c.observe(False, ['cat x'], 'two')
    assert c.remaining == 0
    state = c.observe(False, ['cat x'], 'one')
    assert state['repeated_action_output'] and c.remaining == 2


def test_action_precision_and_thought_only_use_separate_distributions():
    c = ProgressController('precision_recovery')
    c.observe(True, ['bad'], 'Error: bad')
    assert c.parameters(True)[0]['temperature'] == 1.2
    assert c.parameters(False)[0]['temperature'] == .8
    assert c.parameters(False)[0]['presence_penalty'] == .25
    c = ProgressController('thought_recovery')
    c.observe(True, ['bad'], 'Error: bad')
    assert c.parameters(False)[0]['temperature'] == 1.
    assert c.parameters(False)[0]['presence_penalty'] == .5


def test_phase_control_separates_presence_without_changing_thought_exploration():
    c=ProgressController('action_presence0')
    assert c.recipe.always_split
    assert c.parameters(True)[0]==dict(temperature=1.,presence_penalty=.5,top_p=.95,top_k=20)
    assert c.parameters(False)[0]==dict(temperature=1.,presence_penalty=0.,top_p=.95,top_k=20)
    c=ProgressController('split_fixed_control')
    assert c.recipe.always_split and c.parameters(True)[0]==c.parameters(False)[0]


def test_adaptive_pressure_escalates_and_decays_without_reward_inputs():
    c = ProgressController('adaptive_stall')
    c.observe(True, ['bad'], 'Error: bad')
    first = c.parameters(True)[0]['temperature']
    c.observe(True, ['bad2'], 'Error: bad2')
    assert first < c.parameters(True)[0]['temperature'] <= 1.25
    c.observe(False, ['good'], 'new output')
    assert c.parameters(True)[0]['temperature'] < 1.175 + 1e-8
    c.observe(False, ['good2'], 'different output')
    assert c.parameters(True)[0]['temperature'] == 1.


def test_chat_template_mapping_is_converted_to_actual_token_ids():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs['return_dict'] is False
            return {'input_ids': [7, 8, 9], 'attention_mask': [1, 1, 1]}
    assert chat_template_ids(Tokenizer(), []) + [10] == [7, 8, 9, 10]


def test_static_controls_keep_identical_parameters_across_phases_and_errors():
    for name in [n for n in RECIPES if n.startswith('fixed_')]:
        c=ProgressController(name)
        before=c.parameters(True)[0]
        c.observe(True,['bad'],'Error: bad')
        assert c.parameters(False)[0]==before and c.remaining==0
        assert not c.recipe.always_split


@pytest.mark.parametrize('name,reference',[
    ('cool_anchor_thought','thought_recovery'),
    ('cool_anchor_typed','typed_adaptive_stall'),
])
def test_cool_anchors_isolate_the_default_from_feedback_and_preserve_action_policy(name,reference):
    from dataclasses import asdict
    new,old=ProgressController(name),ProgressController(reference)
    changed={key for key,value in asdict(new.recipe).items() if value!=asdict(old.recipe)[key]}
    assert changed=={'thought_temperature','action_temperature'}
    assert new.parameters(True)[0]['temperature']==.8
    assert new.parameters(False)[0]['temperature']==.8
    for controller in [new,old]:
        controller.observe(True,['pytest'],'AssertionError: expected42')
    assert new.parameters(True)[0]==old.parameters(True)[0]
    assert new.parameters(False)[0]['temperature']==.8
    # A clean public cycle decays the window; two return to the static anchor.
    new.observe(False,['echo ok'],'ok')
    new.observe(False,['echo new'],'new')
    assert new.remaining==0 and new.parameters(True)[0]['temperature']==.8


@pytest.mark.parametrize('text,kind',[
    ('main.c:12:3: error: expected semicolon','precision'),
    ('fatal: not a git repository','precision'),
    ('make[1]: *** [build] Error 2','precision'),
    ('E   AssertionError: expected 42','logical'),
    ('thread main panicked at src/main.rs:15','logical'),
])
def test_expanded_detector_recognizes_observed_public_diagnostics(text,kind):
    assert failure_kind(text,False)==kind


def test_typed_repair_cools_actions_and_escalates_repeated_failures_to_strategy_search():
    c=ProgressController('typed_precision06')
    c.observe(False,['gcc main.c'],'main.c:12:3: error: expected semicolon')
    assert c.parameters(True)[0]['temperature']==1.
    assert c.parameters(False)[0]['temperature']==.6
    assert c.parameters(False)[0]['presence_penalty']==0.
    c.observe(False,['gcc main.c'],'main.c:12:3: error: expected semicolon')
    assert c.active_kind=='loop'
    assert c.parameters(True)[0]['temperature']==1.2
    assert c.parameters(False)[0]['temperature']==1.


def test_typed_detector_uses_only_new_output_and_clean_cycles_end_repair():
    c=ProgressController('typed_precision08')
    c.observe(False,['git status'],'fatal: old error',public_delta='new clean output')
    assert c.remaining==0
    c.observe(False,['git log'],'fatal: not a git repository')
    c.observe(False,['pwd'],'/workspace')
    assert c.remaining==1 and c.active_kind=='precision'
    c.observe(False,['ls'],'main.c')
    assert c.remaining==0 and c.parameters(False)[0]['temperature']==1.
