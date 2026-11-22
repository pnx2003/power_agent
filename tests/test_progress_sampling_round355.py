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


def test_action_distribution_switches_only_at_natural_thought_end():
    from power_agent.tb21_progress_sampling_round355 import ProgressSamplingLLM
    from power_agent.code_recipe_sampling_round157 import CodeRecipeLLM
    async def run():
        llm = object.__new__(ProgressSamplingLLM)
        llm.phase_existing_reply_ids = []
        llm.returned_budget = SimpleNamespace(allowance=lambda n: n)
        llm.max_tokens = 100
        llm.phase_think_end_id = 99
        llm.stop_token_ids = [100]
        llm.phase_records = []
        llm.phase_emit = lambda row: None
        llm.progress_controller = ProgressController('precision_recovery')
        llm.progress_controller.observe(True, ['bad'], 'Error: bad')
        calls = []
        async def generate(self, prefix, cap, usage, temperature):
            calls.append((list(prefix), cap, temperature, dict(self.recipe_parameters)))
            ids = [2, 99] if len(calls) == 1 else [3, 100]
            return ids, [0.] * len(ids), [0.] * len(ids), True
        with patch.object(CodeRecipeLLM, '_generate_suffix_at_temperature', generate):
            ids, _, _, _ = await llm._generate_suffix_at_temperature([1], 10, None, 1.)
        assert ids == [2, 99, 3, 100]
        assert [x[2] for x in calls] == [1.2, .8]
        assert calls[1][0] == [1, 2, 99] and calls[1][1] == 8
        assert llm.stop_token_ids == [100]
    asyncio.run(run())


def test_pilot_promotion_extends_scope_without_replacing_zero_grades(tmp_path):
    from scripts import explore_progress_round355 as exploration
    job = dict(id='candidate',policy='pulse_strong',seed=111,stage='pilot',tasks=['a','b'],state='running')
    folder=tmp_path/'jobs/candidate';folder.mkdir(parents=True)
    cached={'a':0,'b':1}
    (folder/'terminal_scores.json').write_text(json.dumps(dict(scores=cached)))
    plan=dict(jobs=[job],full_tasks=['a','b','c'],control_scores={'a':0,'b':0,'c':1},control_source='fixed')
    with patch.object(exploration,'R',tmp_path):
        exploration.promote(plan,job)
    assert job['stage']=='full' and job['state']=='queued'
    assert job['tasks']==['a','b','c']
    assert json.loads((folder/'terminal_scores.json').read_text())['scores']==cached


def test_independent_validation_never_uses_exploratory_seed_control(tmp_path):
    from scripts import explore_progress_round355 as exploration
    candidate=dict(id='candidate222',policy='pulse_strong',seed=222,tasks=['a'])
    control=dict(id='fixed222',policy='fixed_explore',seed=222,tasks=['a'])
    folder=tmp_path/'jobs/fixed222';folder.mkdir(parents=True)
    (folder/'terminal_scores.json').write_text(json.dumps(dict(scores={'a':0})))
    with patch.object(exploration,'R',tmp_path):
        assert exploration.control_scores(dict(jobs=[candidate,control],control_scores={'a':1}),candidate)=={'a':0}


def test_runner_custom_agent_changes_only_requested_import_and_policy():
    from scripts.run_terminal_research_round335 import build_config
    from pathlib import Path
    template=dict(agent=dict(kwargs={}),environment=dict(kwargs={}))
    job=dict(policy='pulse_mild',seed=111,agent_import_path='power_agent.tb21_progress_sampling_round355:ProgressSamplingAgent')
    actual=build_config(template,job,'task','http://probe/v1','trial',Path('/tmp/progress-test'))
    assert actual['agent']['import_path']==job['agent_import_path']
    assert actual['agent']['kwargs']['registered_policy']=='pulse_mild'
    assert template['agent']=={'kwargs':{}}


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


def test_run_metadata_reports_the_actual_anchor_and_no_length_gate():
    from power_agent.tb21_progress_sampling_round355 import ProgressSamplingAgent,RegisteredTerminalAgent
    async def run():
        agent=object.__new__(ProgressSamplingAgent)
        agent.progress_recipe='cool_anchor_typed'
        agent.progress_records=[]
        agent._llm=SimpleNamespace(progress_controller=ProgressController(agent.progress_recipe))
        context=SimpleNamespace(metadata={})
        async def inherited(*args):
            context.metadata['registered_sampling_round335']=dict(thinking_boundary=8192)
        with patch.object(RegisteredTerminalAgent,'run',inherited):
            await agent.run('task',None,context)
        metadata=context.metadata['progress_sampling_round355']
        assert metadata['base']['temperature']==.8 and metadata['action_base']['temperature']==.8
        assert metadata['length_gate_used'] is False
        assert context.metadata['registered_sampling_round335']['thinking_boundary'] is None
    asyncio.run(run())


def test_a_cooler_static_anchor_alone_is_not_adaptive_intervention_evidence(tmp_path):
    from scripts import explore_progress_round355 as exploration
    job=dict(id='cool',tasks=['a'],recipe=dict(thought_temperature=.8,thought_presence=.5,always_split=False))
    folder=tmp_path/'jobs/cool';folder.mkdir(parents=True)
    outcome=folder/'outcome.json'
    (folder/'terminal_scores.json').write_text(json.dumps(dict(selected_outcomes={'a':str(outcome)})))
    def write_phase(temperature):
        outcome.write_text(json.dumps(dict(actor_metadata=dict(metadata=dict(registered_sampling_round335=dict(
            phases=[dict(returned_tokens=3,reply_serial=1,parameters=dict(temperature=temperature,presence_penalty=.5,top_p=.95,top_k=20))]))))))
    with patch.object(exploration,'R',tmp_path):
        write_phase(.8)
        assert not exploration.intervention_observed(job)
        write_phase(1.175)
        assert exploration.intervention_observed(job)


def test_detached_trial_actors_are_detected_for_coordinator_adoption(tmp_path):
    from scripts import explore_progress_round355 as exploration
    folder=tmp_path/'jobs/batch';folder.mkdir(parents=True)
    (folder/'terminal_manifest.json').write_text(json.dumps(dict(rows=[dict(pid=11),dict(pid=12),dict(task='not_spawned')])))
    with patch.object(exploration,'R',tmp_path),patch.object(exploration,'process_live',side_effect=lambda pid:pid==11):
        assert exploration.live_manifest_actors(dict(id='batch'))==[11]


def test_old_fork_failure_is_not_reused_after_a_normal_coordinator_exit(tmp_path):
    from scripts import explore_progress_round355 as exploration
    folder=tmp_path/'jobs/batch';folder.mkdir(parents=True)
    path=folder/'worker.log';path.write_text('BlockingIOError: [Errno 11] Resource temporarily unavailable\n')
    job=dict(id='batch')
    with patch.object(exploration,'R',tmp_path):
        assert exploration.fresh_fork_failure(job)
        assert not exploration.fresh_fork_failure(job)
        with path.open('a') as stream:stream.write('another failure\nBlockingIOError: [Errno 11] Resource temporarily unavailable\n')
        assert exploration.fresh_fork_failure(job)


def test_validation_waits_for_all_screens_and_uses_the_strongest_static(tmp_path):
    from scripts import explore_progress_round355 as exploration
    candidate=dict(id='candidate',policy='pulse_strong',seed=111,stage='full',tasks=['a','b','c'],state='finished')
    control=dict(id='control',policy='fixed_t100_p075',seed=111,stage='full',tasks=['a','b','c'],state='finished')
    pending=dict(id='pending',policy='loop_escape',seed=111,stage='pilot',tasks=['a'],state='running')
    for job,values in [(candidate,{'a':1,'b':1,'c':1}),(control,{'a':0,'b':0,'c':1})]:
        folder=tmp_path/'jobs'/job['id'];folder.mkdir(parents=True)
        (folder/'terminal_scores.json').write_text(json.dumps(dict(scores=values)))
    plan=dict(jobs=[candidate,control,pending],full_tasks=['a','b','c'],control_scores={'a':0,'b':0,'c':0})
    with patch.object(exploration,'R',tmp_path),patch.object(exploration,'intervention_observed',return_value=True):
        exploration.freeze_validation(plan)
        assert 'validation_selection' not in plan
        pending['state']='needs_attention'
        exploration.freeze_validation(plan)
    assert plan['validation_selection']['control_policy']=='fixed_t100_p075'
    validation=[j for j in plan['jobs'] if j['seed']==222]
    assert {j['policy'] for j in validation}=={'pulse_strong','fixed_t100_p075'}
    assert validation[0]['task_endpoints']==validation[1]['task_endpoints']


def test_tail_batches_release_preparation_capacity_without_replacing_grades(tmp_path):
    from scripts import explore_progress_round355 as exploration
    running=[]
    for i in range(8):
        job=dict(id=f'running{i}',tasks=[f't{n}' for n in range(24)],stage='pilot',state='running',live_trial_limit=16)
        running.append(job)
        folder=tmp_path/'jobs'/job['id'];folder.mkdir(parents=True)
        # Eight long tails each have eight unknown tasks; valid zeros stay valid.
        (folder/'terminal_scores.json').write_text(json.dumps(dict(scores={f't{n}':0 for n in range(16)})))
    queued=[dict(id=f'queued{i}',tasks=[f't{n}' for n in range(24)],stage='pilot',state='queued',live_trial_limit=16) for i in range(8)]
    plan=dict(jobs=running+queued,maximum_parallel_batches=24,prepared_trial_target=128)
    with patch.object(exploration,'R',tmp_path):
        selected=exploration.admissions(plan)
        assert len(selected)==4
        assert sum(exploration.trial_reservation(j) for j in running+selected)==128


def test_validation_task_endpoint_does_not_drift_to_an_idle_different_server():
    from scripts.run_terminal_research_round335 import eligible_backends
    occupied={'http://a:18600':4,'http://b:18600':0}
    job=dict(task_endpoints={'paired_task':'http://a:18600'})
    assert eligible_backends(job,'paired_task',occupied,8)==['http://a:18600']
    assert eligible_backends(job,'paired_task',occupied,4)==[]
    assert eligible_backends({},'ordinary_task',occupied,8)==list(occupied)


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


def test_early_full_scope_requires_coverage_and_keeps_all_valid_zeros(tmp_path):
    from scripts import explore_progress_round355 as exploration
    tasks=[f't{i}' for i in range(24)]
    job=dict(id='candidate',policy='loop_escape',seed=111,stage='pilot',state='running',tasks=tasks)
    folder=tmp_path/'jobs/candidate';folder.mkdir(parents=True)
    values={t:int(i<2) for i,t in enumerate(tasks[:16])}
    path=folder/'terminal_scores.json';path.write_text(json.dumps(dict(scores=values)))
    plan=dict(full_tasks=tasks+[f'x{i}' for i in range(65)],control_scores=dict.fromkeys(tasks,0),control_source='fixed')
    with patch.object(exploration,'R',tmp_path):
        assert exploration.early_gain(plan,job)[1]==2
        exploration.extend_scope(plan,job,values,2,'early_screen')
    assert len(job['tasks'])==89 and job['stage']=='full'
    assert json.loads(path.read_text())['scores']==values


def test_only_one_full_run_can_use_bounded_preparation_headroom(tmp_path):
    from scripts import explore_progress_round355 as exploration
    running=[dict(id=f'r{i}',tasks=list(range(24)),stage='pilot',state='running',live_trial_limit=16) for i in range(8)]
    queued=[dict(id=f'f{i}',tasks=list(range(89)),stage='full',state='queued',live_trial_limit=16) for i in range(2)]
    queued.append(dict(id='pilot',tasks=list(range(24)),stage='pilot',state='queued',live_trial_limit=16))
    with patch.object(exploration,'R',tmp_path):
        selected=exploration.admissions(dict(jobs=running+queued,prepared_trial_target=128,
            full_run_preparation_headroom=16,maximum_parallel_batches=24))
    assert [j['id'] for j in selected]==['f0']


def test_trigger_flag_without_actual_sampling_change_cannot_qualify_a_method(tmp_path):
    from scripts import explore_progress_round355 as exploration
    folder=tmp_path/'jobs/candidate';folder.mkdir(parents=True)
    outcome=tmp_path/'outcome.json'
    phase=dict(returned_tokens=10,reply_serial=1,parameters=dict(temperature=1.,presence_penalty=.5,top_p=.95,top_k=20))
    data=dict(actor_metadata=dict(metadata=dict(registered_sampling_round335=dict(phases=[phase]),
        progress_sampling_round355=dict(observations=[dict(active=True)]))))
    outcome.write_text(json.dumps(data));(folder/'terminal_scores.json').write_text(json.dumps(dict(
        selected_outcomes={'task':str(outcome)})))
    job=dict(id='candidate',tasks=['task'],recipe={})
    with patch.object(exploration,'R',tmp_path):
        assert exploration.intervention_observed(job) is False
        phase['parameters']['temperature']=1.2;outcome.write_text(json.dumps(data))
        assert exploration.intervention_observed(job) is True
