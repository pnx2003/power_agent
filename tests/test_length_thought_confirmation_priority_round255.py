import json
import os

from scripts import sampling_feedback_confirmation_round235 as confirmation
from test_feedback_confirmation_round235 import write_screen


def predecessors(art):
    write_screen(art,0,dict(screen_feedback_recipe=8,native_stats=8,code_recipe=7))
    write_screen(art,1,dict(native_screen_feedback_recipe=8,native_stats=7,code_recipe=8))


def test_only_full_length_candidate_after_negative_progress_and_prior_candidate_keeps_priority(tmp_path,monkeypatch):
    monkeypatch.setattr(confirmation,'ART',tmp_path);predecessors(tmp_path)
    write_screen(tmp_path,2,dict(native_public_progress=7,native_stats=8,code_recipe=8))
    scores=dict(length_thought_native=11,native_stats=8,code_recipe=8)
    write_screen(tmp_path,3,scores,complete=False)
    assert confirmation.select_development_candidate()['selected'] is None
    write_screen(tmp_path,3,scores)
    assert confirmation.select_development_candidate()['selected']['candidate']=='length_thought_native'
    write_screen(tmp_path,2,dict(native_public_progress=10,native_stats=8,code_recipe=8))
    assert confirmation.select_development_candidate()['selected']['candidate']=='native_public_progress'


def test_length_candidate_cannot_skip_running_predecessor(tmp_path,monkeypatch):
    monkeypatch.setattr(confirmation,'ART',tmp_path);predecessors(tmp_path)
    write_screen(tmp_path,2,dict(native_public_progress=7,native_stats=8,code_recipe=8),complete=False)
    write_screen(tmp_path,3,dict(length_thought_native=11,native_stats=8,code_recipe=8))
    assert confirmation.select_development_candidate()['selected'] is None


def test_successor_pause_acknowledgement_actual_death_cleanup_and_audit_are_all_required(tmp_path,monkeypatch):
    monkeypatch.setattr(confirmation,'ART',tmp_path);tag=confirmation.SCREENS[3][0];endpoint='http://host:1234/v1'
    def save(name,obj):(tmp_path/name).write_text(json.dumps(obj))
    q=dict(pid=os.getpid(),phase='running',previous_confirmation_pause_acknowledged=False,
        rows=[dict(task='t',arm='length_thought_native',endpoint=endpoint,phase='driver_started',pid=os.getpid())])
    save(f'tb21_queue_{tag}.json',q)
    save('length_thought_start_gate_round255_20261017.json',dict(previous_confirmation_priority=True))
    a=dict(records=[dict(task='t',arm='length_thought_native',phase='terminal',resources=True,cleanup=True)])
    audit=dict(static_records=[dict(task='t',arm='length_thought_native',all_checked_consistent=True)])
    save(f'tb21_analysis_{tag}.json',a);save(f'sampling_mechanism_audit_{tag}.json',audit)
    assert not confirmation.successor_drained(endpoint)
    q['previous_confirmation_pause_acknowledged']=True;save(f'tb21_queue_{tag}.json',q)
    assert not confirmation.successor_drained(endpoint)
    q['rows'][0]['pid']=None;save(f'tb21_queue_{tag}.json',q)
    a['records'][0]['cleanup']=False;save(f'tb21_analysis_{tag}.json',a)
    assert not confirmation.successor_drained(endpoint)
    a['records'][0]['cleanup']=True;save(f'tb21_analysis_{tag}.json',a)
    audit['static_records'][0]['all_checked_consistent']=False;save(f'sampling_mechanism_audit_{tag}.json',audit)
    assert not confirmation.successor_drained(endpoint)
    audit['static_records'][0]['all_checked_consistent']=True;save(f'sampling_mechanism_audit_{tag}.json',audit)
    assert confirmation.successor_drained(endpoint)


def test_complete_dead_successor_does_not_need_a_pause_handshake(tmp_path,monkeypatch):
    monkeypatch.setattr(confirmation,'ART',tmp_path);tag=confirmation.SCREENS[3][0]
    path=tmp_path/f'tb21_queue_{tag}.json'
    path.write_text(json.dumps(dict(pid=None,phase='terminal',rows=[])))
    assert confirmation.successor_drained('http://host:1234/v1')


def test_length_confirmation_uses_completed_progress_predecessor_and_four_total_slots(tmp_path,monkeypatch):
    monkeypatch.setattr(confirmation,'ART',tmp_path);monkeypatch.setattr(confirmation,'AUDIT',tmp_path/'own_audit.json')
    endpoint='http://host:1234/v1';tag=confirmation.SCREENS[2][0]
    monkeypatch.setattr(confirmation,'endpoints_ready',lambda m:{endpoint:True})
    monkeypatch.setattr(confirmation,'snapshot',lambda:dict(reservations=[dict(endpoint='host:1234',owner_pid=-1,slots=1)]))
    for kind,obj in [('queue',dict(rows=[dict(task='t',arm='native_public_progress',endpoint=endpoint,phase='driver_terminal',pid=None)])),
                     ('analysis',dict(attempts_complete=True,records=[dict(task='t',arm='native_public_progress',phase='terminal',resources=True,cleanup=True)]))]:
        (tmp_path/f'tb21_{kind}_{tag}.json').write_text(json.dumps(obj))
    (tmp_path/f'sampling_mechanism_audit_{tag}.json').write_text(json.dumps(dict(static_records=[dict(task='t',arm='native_public_progress',all_checked_consistent=True)])))
    manifest=dict(development_tag=confirmation.SCREENS[3][0],rows=[dict(endpoint=endpoint)])
    assert confirmation.endpoint_admission(manifest,dict(rows=[]))[endpoint]==3
