from dataclasses import asdict
import pytest

from power_agent.clawarena_progress_round371 import ClawProgress
from power_agent.progress_sampling_round355 import ProgressController,RECIPES
from power_agent.skillsbench_feedback_signal_round310 import tool_error
from scripts.confirm_progress_method_round375 import gate


@pytest.fixture(autouse=True)
def isolated_live_priority(tmp_path,monkeypatch):
    from power_agent import experiment_priority_round376 as priority
    monkeypatch.setattr(priority,'PRIORITY',tmp_path/'priority.json')


def public_result(text,call='a'):
    return [dict(role='user',content='Solve task'),dict(role='assistant',tool_calls=[
        dict(id=call,function=dict(name='Bash',arguments='{"command":"check"}'))]),
        dict(role='tool',tool_call_id=call,content=text)]


def test_skills_exit_code_feedback_drives_the_shared_method_without_reading_grades():
    adapter=ClawProgress(asdict(RECIPES['typed_adaptive_stall']),error_detector=tool_error)
    state=adapter.plan(public_result('Exit code 1\nCommand failed'))
    assert state['state']['active'] and state['thought_parameters']['temperature']>1.
    assert state['action_parameters']['temperature']==1.
    assert not adapter.plan(public_result('Exit code 1\nCommand failed'))['observed_new_public_cycle']
    assert state['verifier_feedback_used'] is False


def test_ablation_precision_action_preserves_thought_policy_but_removes_action_repair():
    full=ProgressController('typed_adaptive_stall');ablated=ProgressController('ablate_precision_action')
    for c in [full,ablated]:c.observe(False,['compile'],'main.c:2: error: missing semicolon')
    assert full.parameters(True)==ablated.parameters(True)
    assert full.parameters(False)[0]['temperature']==.8
    assert ablated.parameters(False)[0]['temperature']==1.


def test_removing_types_changes_precision_routing_and_no_loop_removes_repeat_trigger():
    full=ProgressController('typed_adaptive_stall');untyped=ProgressController('ablate_error_types')
    for c in [full,untyped]:c.observe(False,['compile'],'main.c:2: error: missing semicolon')
    assert full.parameters(True)[0]['temperature']==1.
    assert untyped.parameters(True)[0]['temperature']>1.
    no_loop=ProgressController('typed_no_loop')
    for _ in range(2):no_loop.observe(False,['same'],'unchanged')
    assert not no_loop.last['active']


def test_replication_requires_beating_both_fixed_exploration_and_stronger_static():
    rows=[dict(policy='typed_adaptive_stall',score=.4),dict(policy='fixed_explore',score=.35),
          dict(policy='fixed_t080_p050',score=.42)]
    assert gate(rows) is None
    rows[0]['score']=.45
    assert gate(rows)['control_policy']=='fixed_t080_p050'
    assert gate(rows[1:]) is None


def test_terminal_admission_accepts_full_ablation_and_replication_stages(tmp_path,monkeypatch):
    from scripts import explore_progress_round355 as experiment
    monkeypatch.setattr(experiment,'R',tmp_path)
    jobs=[dict(id=stage,stage=stage,state='queued',tasks=['a'],live_trial_limit=1,policy='fixed_explore',seed=111)
          for stage in ['ablation','replication','full']]
    admitted=experiment.admissions(dict(jobs=jobs,prepared_trial_target=3))
    assert len(admitted)==3 and admitted[0]['stage']=='replication'


def test_primary_priority_blocks_secondary_intake_but_allows_primary(tmp_path):
    from power_agent import experiment_priority_round376 as priority
    priority.PRIORITY.write_text('{"primary_pending":true}')
    assert not priority.defer('typed_adaptive_stall',111)
    assert priority.defer('typed_no_loop',111)
    assert priority.defer('typed_adaptive_stall',222)
    priority.PRIORITY.write_text('{"primary_pending":false}')
    assert not priority.defer('typed_no_loop',111)


def test_finished_vm_is_claimed_once_and_cannot_be_reused_by_old_cohort(tmp_path,monkeypatch):
    from power_agent import skills_vm_pool_round376 as pool
    monkeypatch.setattr(pool,'POOL',tmp_path/'pool.json')
    pool.offer('one','control')
    assert pool.moved_elsewhere('one','control')
    assert pool.claim('method')=='one'
    pool.offer('one','control')
    assert pool.claim('other') is None
    assert not pool.moved_elsewhere('one','method')
    pool.offer('one','method')
    assert pool.claim('next')=='one'


def test_vm_start_gate_serializes_creation_without_holding_running_vm_capacity(tmp_path,monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time
    from power_agent import agentbay_launch_round377 as launch
    monkeypatch.setattr(launch,'STATE',tmp_path/'launch.json')
    current=0;peak=0;lock=threading.Lock()
    def start():
        nonlocal current,peak
        with launch.launch_slot(interval=0):
            with lock:current+=1;peak=max(peak,current)
            time.sleep(.02)
            with lock:current-=1
        # A live VM does not retain the creation lock.
        return 'running'
    with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(lambda _:start(),range(4)))
    assert peak==1 and results==['running']*4
