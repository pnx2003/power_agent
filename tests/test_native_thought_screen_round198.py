import json
import os

from scripts import tb21_native_thought_screen_round198 as study

LOCAL='http://127.0.0.1:18610/v1'
REMOTE='http://109.22.128.148:18600/v1'
MANIFEST=dict(rows=[dict(endpoint=LOCAL),dict(endpoint=REMOTE)])


def rows(values):
    return [dict(task=str(i),arm=arm,reward=value,valid=value is not None)
            for arm,scores in values.items()for i,value in enumerate(scores)]


def test_only_primary_is_eligible_and_development_code_tie_is_not_a_confirmed_win():
    data=rows(dict(native_stats=[1,0,0],code_recipe=[1,1,0],
        native_thought_precise_action=[1,1,0],split_native_control=[1,1,1]))
    assert study.selection(data,False)['candidate']is None
    assert study.selection(data,True)['candidate']==study.PRIMARY
    for row in data:
        if row['arm']==study.PRIMARY and row['task']=='1':row['reward']=0
    result=study.selection(data,True)
    assert result['candidate']is None and result['status']=='invariant_no_candidate'


def test_missing_control_grade_requires_same_candidate_in_every_assignment():
    data=rows(dict(native_stats=[1,0,0],code_recipe=[1,1,None],
        native_thought_precise_action=[1,1,0],split_native_control=[1,0,0]))
    assert study.selection(data,True)['status']=='unresolved_missing_scores'
    for row in data:
        if row['arm']==study.PRIMARY and row['task']=='2':row['reward']=1
    assert study.selection(data,True)['candidate']==study.PRIMARY


def setup_gate(tmp_path,monkeypatch,pid=None):
    monkeypatch.setattr(study,'ART',tmp_path)
    monkeypatch.setattr(study,'TRANSPORT',tmp_path/'transport.json')
    monkeypatch.setattr(study,'AUDIT',tmp_path/'new_audit.json')
    monkeypatch.setattr(study,'endpoints_ready',lambda m:{r['endpoint']:True for r in m['rows']})
    old_rows=[dict(task='local_task',arm='native_stats',endpoint=LOCAL,phase='driver_terminal',pid=pid),
              dict(task='remote_task',arm='native_stats',endpoint=REMOTE,phase='driver_terminal',pid=None)]
    data={
        'tb21_queue_'+study.PREVIOUS+'.json':dict(phase='running',pid=os.getpid(),rows=old_rows),
        'tb21_analysis_'+study.PREVIOUS+'.json':dict(planned=64,attempts_complete=True,
            records=[dict(task=r['task'],arm=r['arm'],phase='terminal',resources=True,cleanup=True)for r in old_rows],
            selection=dict(status='invariant_no_candidate',bounds=dict(
                native_stats=dict(lower=6,upper=6),code_recipe=dict(lower=9,upper=10),
                phase_recipe=dict(lower=8,upper=9),split_general_control=dict(lower=6,upper=8)))),
        'sampling_mechanism_audit_'+study.PREVIOUS+'.json':dict(terminal_checked=64,all_checked_consistent=True,
            static_records=[dict(task=r['task'],arm=r['arm'],errors=[])for r in old_rows],phase_records=[]),
        'endpoint_qualification.json':{e:dict(offline=False,qualified=True,arms=study.PHASE_ARMS)for e in [LOCAL,REMOTE]}}
    for name,value in data.items():(tmp_path/name).write_text(json.dumps(value))


def test_live_old_local_worker_blocks_local_while_idle_remote_is_released(tmp_path,monkeypatch):
    setup_gate(tmp_path,monkeypatch,os.getpid())
    gate=study.launch_gate(MANIFEST)
    assert gate['passed'] and not gate['complete']
    assert gate['endpoint_admission']=={LOCAL:False,REMOTE:True}


def test_gate_requires_previous_favorable_bound_to_rule_out_its_frozen_winner(tmp_path,monkeypatch):
    setup_gate(tmp_path,monkeypatch)
    assert study.launch_gate(MANIFEST)['passed']
    path=tmp_path/('tb21_analysis_'+study.PREVIOUS+'.json')
    data=json.loads(path.read_text());data['selection']['bounds']['phase_recipe']['upper']=10
    path.write_text(json.dumps(data))
    assert not study.launch_gate(MANIFEST)['passed']


def test_offline_transport_never_opens_new_formal_admission(tmp_path,monkeypatch):
    setup_gate(tmp_path,monkeypatch)
    path=tmp_path/'endpoint_qualification.json';data=json.loads(path.read_text())
    for item in data.values():item['offline']=True
    path.write_text(json.dumps(data))
    assert not study.launch_gate(MANIFEST)['passed']


def test_current_mechanism_mismatch_stops_new_admissions(tmp_path,monkeypatch):
    setup_gate(tmp_path,monkeypatch)
    study.AUDIT.write_text(json.dumps(dict(all_checked_consistent=False)))
    assert not study.launch_gate(MANIFEST)['passed']


def test_missing_old_endpoint_audit_blocks_that_endpoint(tmp_path,monkeypatch):
    setup_gate(tmp_path,monkeypatch)
    path=tmp_path/('sampling_mechanism_audit_'+study.PREVIOUS+'.json')
    data=json.loads(path.read_text());data['static_records']=data['static_records'][:1]
    path.write_text(json.dumps(data))
    assert study.launch_gate(MANIFEST)['endpoint_admission']=={LOCAL:True,REMOTE:False}


def test_old_endpoint_cleanup_failure_cannot_release_it(tmp_path,monkeypatch):
    setup_gate(tmp_path,monkeypatch)
    path=tmp_path/('tb21_analysis_'+study.PREVIOUS+'.json')
    data=json.loads(path.read_text());data['records'][1]['cleanup']=False
    path.write_text(json.dumps(data))
    assert study.launch_gate(MANIFEST)['endpoint_admission']=={LOCAL:True,REMOTE:False}
