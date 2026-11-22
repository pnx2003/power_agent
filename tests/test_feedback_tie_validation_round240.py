import json

from scripts import sampling_feedback_tie_validation_round240 as validation


def fixture(monkeypatch,tmp_path,*,code=10,active=2,ready=True,strict=False):
    monkeypatch.setattr(validation,'ART',tmp_path)
    primary='native_screen_feedback_recipe'
    status='eligible' if strict else 'negative' if ready else 'waiting_development'
    evidence=dict(status=status,tag=validation.SCREENS[1][0],source_snapshot='fixture-source',
        adverse_net_versus_native=3,bounds={primary:dict(lower=10,upper=10),
        'native_stats':dict(lower=7,upper=7),'code_recipe':dict(lower=code,upper=code)})
    monkeypatch.setattr(validation,'screen_evidence',lambda tag,arm:
        evidence if arm==primary else dict(status='negative',tag=tag))
    records=[dict(task=str(i),arm=arm,valid=True,reward=int(i<count))
        for arm,count in [(primary,10),('native_stats',7),('code_recipe',code)] for i in range(16)]
    (tmp_path/('tb21_analysis_'+validation.SCREENS[1][0]+'.json')).write_text(json.dumps(dict(records=records)))
    checks=[dict(task=str(i),arm=primary,all_checked_consistent=True,
                 returned_modes=dict(filtered=int(7<=i<7+active))) for i in range(16)]
    (tmp_path/('sampling_mechanism_audit_'+validation.SCREENS[1][0]+'.json')).write_text(
        json.dumps(dict(static_records=checks)))


def test_supplementary_tie_retains_original_negative_verdict(monkeypatch,tmp_path):
    fixture(monkeypatch,tmp_path)
    decision=validation.select_development_candidate()
    assert decision['selected']['candidate']=='native_screen_feedback_recipe'
    assert decision['selected']['old_strict_screen_passed'] is False
    assert decision['selected']['status']=='negative'
    assert len(decision['selected']['actual_recovery_native_win_tasks'])==2


def test_no_partial_or_below_code_or_unactivated_candidate(monkeypatch,tmp_path):
    fixture(monkeypatch,tmp_path,ready=False)
    assert validation.select_development_candidate()['selected'] is None
    fixture(monkeypatch,tmp_path,code=11)
    assert validation.select_development_candidate()['selected'] is None
    fixture(monkeypatch,tmp_path,active=1)
    assert validation.select_development_candidate()['selected'] is None


def test_strict_winner_uses_original235_route(monkeypatch,tmp_path):
    fixture(monkeypatch,tmp_path,strict=True,code=9)
    decision=validation.select_development_candidate()
    assert decision['selected'] is None
    assert decision['status']=='use_strict235_route'


def test_completed_strict_progress_winner_keeps_priority(monkeypatch,tmp_path):
    fixture(monkeypatch,tmp_path)
    prior=validation.screen_evidence
    monkeypatch.setattr(validation,'screen_evidence',lambda tag,arm:
        dict(status='eligible',tag=tag) if arm=='native_public_progress' else prior(tag,arm))
    assert validation.select_development_candidate()['status']=='use_strict235_route'


def test_no_priority_request_before_full_development(monkeypatch,tmp_path):
    fixture(monkeypatch,tmp_path,ready=False)
    assert validation.request_priority()['approved'] is False
    assert not (tmp_path/'feedback_tie_validation_priority_round240_20261017.json').exists()


def test_validation_waits_for_coordinator_pause_acknowledgement(monkeypatch,tmp_path):
    monkeypatch.setattr(validation,'ART',tmp_path)
    monkeypatch.setattr(validation,'AUDIT',tmp_path/'audit.json')
    endpoint='http://host:1234/v1'
    monkeypatch.setattr(validation,'endpoints_ready',lambda m:{endpoint:True})
    monkeypatch.setattr(validation,'snapshot',lambda:dict(reservations=[]))
    tag=validation.SCREENS[2][0]
    q=tmp_path/('tb21_queue_'+tag+'.json')
    q.write_text(json.dumps(dict(rows=[],supplementary_pause_acknowledged=False)))
    (tmp_path/('tb21_analysis_'+tag+'.json')).write_text(json.dumps(dict(records=[])))
    (tmp_path/('sampling_mechanism_audit_'+tag+'.json')).write_text(json.dumps(dict(static_records=[])))
    (tmp_path/'feedback_tie_validation_priority_round240_20261017.json').write_text(json.dumps(
        dict(approved=True,validation_tag=validation.TAG)))
    (tmp_path/'native_public_progress_start_gate_round226_20261017.json').write_text(json.dumps(
        dict(supplementary_validation_priority=True)))
    manifest=dict(rows=[dict(endpoint=endpoint)])
    assert validation.endpoint_admission(manifest,dict(rows=[]))[endpoint]==0
    q.write_text(json.dumps(dict(rows=[],supplementary_pause_acknowledged=True)))
    assert validation.endpoint_admission(manifest,dict(rows=[]))[endpoint]==4
