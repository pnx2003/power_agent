import json

from scripts import tb21_singleton_length_screen_round269 as study


def record(arm,success=True,valid=True):
    return dict(arm=arm,valid=valid,reward=int(success) if valid else None,task='task')


def test_partial_results_never_qualify_and_full_candidate_must_beat_both_references():
    rows=[record(study.PRIMARY),record('native_stats',False),record('code_recipe',False),
          record('chunk_length_thought_control',False)]
    assert study.selection(rows,False)['candidate'] is None
    assert study.selection(rows,True)['candidate']==study.PRIMARY
    rows[2]=record('code_recipe')
    assert study.selection(rows,True)['status']=='invariant_no_candidate'
    rows[2]=record('code_recipe',valid=False)
    assert study.selection(rows,True)['candidate'] is None


def test_completed_predecessor_positive_or_missing_score_review_has_priority():
    assert not study.previous_confirmation_priority(dict(attempts_complete=False,selection=dict(status='invariant_candidate')))
    assert not study.previous_confirmation_priority(dict(attempts_complete=True,selection=dict(status='invariant_no_candidate')))
    for status in ['invariant_candidate','unresolved_missing_scores','waiting_complete_development']:
        assert study.previous_confirmation_priority(dict(attempts_complete=True,selection=dict(status=status)))


def test_foreign_slots_reduce_total_capacity_below_four(monkeypatch):
    monkeypatch.setattr(study,'snapshot',lambda:dict(reservations=[
        dict(endpoint='109.22.128.148:18600',owner_pid=1,slots=3),
        dict(endpoint='109.22.128.148:18600',owner_pid=99,slots=1)]))
    assert study.available_capacity('http://109.22.128.148:18600/v1',dict(rows=[dict(pid=1)]))==3
    assert study.available_capacity('http://109.22.128.148:18600/v1',dict(rows=[]))==0


def test_missing_or_positive_predecessor_release_does_not_spawn_qualification(monkeypatch):
    def forbidden(*a,**kw):raise AssertionError('Qualification must wait actual drain')
    monkeypatch.setattr(study.subprocess,'Popen',forbidden)
    study.maybe_launch_local_qualification({},dict(confirmation_priority_integration_complete=True))
    study.maybe_launch_local_qualification({},dict(confirmation_priority_integration_complete=True,
        previous_confirmation_priority=True,endpoint_release={'http://127.0.0.1:18610/v1':dict(previous_settled=True)}))


def test_per_endpoint_drain_real_transport_and_priority_integration(monkeypatch,tmp_path):
    remote='http://109.22.128.148:18600/v1';local='http://127.0.0.1:18610/v1'
    monkeypatch.setattr(study,'ART',tmp_path);monkeypatch.setattr(study,'AUDIT',tmp_path/'own_audit.json')
    monkeypatch.setattr(study,'TRANSPORT',tmp_path/'transport');monkeypatch.setattr(study,'PROTOCOL',tmp_path/'protocol.json')
    monkeypatch.setattr(study,'process_live',lambda p:p==12)
    monkeypatch.setattr(study,'endpoints_ready',lambda m:{r['endpoint']:True for r in m['rows']})
    def write(p,obj):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj))
    old=study.PREVIOUS
    write(tmp_path/f'tb21_queue_{old}.json',dict(rows=[
        dict(task='a',arm='native_stats',endpoint=remote,pid=11,phase='driver_terminal'),
        dict(task='b',arm='native_stats',endpoint=local,pid=12,phase='driver_started')]))
    analysis=dict(attempts_complete=False,selection=dict(status='waiting_complete_development'),records=[
        dict(task=t,arm='native_stats',phase='terminal',resources=True,cleanup=True) for t in ['a','b']])
    write(tmp_path/f'tb21_analysis_{old}.json',analysis)
    write(tmp_path/f'sampling_mechanism_audit_{old}.json',dict(static_records=[
        dict(task=t,arm='native_stats',all_checked_consistent=True) for t in ['a','b']]))
    write(tmp_path/'singleton_length_audit_cpu_round267_20261017/result.json',dict(complete=True,independent_deadline_audit_consistent=True))
    write(study.TRANSPORT/'remote148/result.json',dict(qualified=True,actor_released=True,unknown_usage_requests=0,records=[{}]*26))
    write(study.PROTOCOL,dict(confirmation_priority_integration_complete=True))
    write(study.TRANSPORT/'remote148/registration.json',dict(pid=None))
    monkeypatch.setattr(study,'select_development_candidate',lambda:dict(selected=None,status='waiting_development'))
    manifest=dict(rows=[dict(endpoint=remote),dict(endpoint=local)])
    gate=study.launch_gate(manifest)
    assert gate['endpoint_admission']=={remote:True,local:False}
    write(study.PROTOCOL,dict(confirmation_priority_integration_complete=False))
    assert not study.launch_gate(manifest)['passed']
    write(study.PROTOCOL,dict(confirmation_priority_integration_complete=True))
    analysis.update(attempts_complete=True,selection=dict(status='invariant_candidate'))
    write(tmp_path/f'tb21_analysis_{old}.json',analysis)
    assert not study.launch_gate(manifest)['passed']
