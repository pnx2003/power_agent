import json
import os

from scripts import tb21_phase_sampling_round192 as study


def records(scores):
    return [dict(task=str(i),arm=arm,reward=value,valid=value is not None)
            for arm,values in scores.items() for i,value in enumerate(values)]


def test_full_development_selects_phase_first_only_after_beating_both_fresh_controls():
    rows=records(dict(native_stats=[1,0,0],code_recipe=[1,0,0],
                      phase_recipe=[1,1,0],split_general_control=[1,1,0]))
    assert study.selection(rows,False)['candidate'] is None
    assert study.selection(rows,True)['candidate']=='phase_recipe'
    for row in rows:
        if row['arm']=='code_recipe' and row['task']=='1':row.update(reward=1)
    assert study.selection(rows,True)['status']=='invariant_no_candidate'


def test_unknown_grades_do_not_pick_a_winner_unless_every_assignment_agrees():
    rows=records(dict(native_stats=[1,0,0],code_recipe=[1,0,0],
                      phase_recipe=[1,1,None],split_general_control=[1,1,1]))
    assert study.selection(rows,True)['status']=='unresolved_missing_scores'
    for row in rows:
        if row['arm']=='split_general_control' and row['task']=='2':row.update(reward=0)
    assert study.selection(rows,True)['candidate']=='phase_recipe'


def gate_fixture(tmp_path,monkeypatch,pid):
    monkeypatch.setattr(study,'ART',tmp_path)
    monkeypatch.setattr(study,'TRANSPORT',tmp_path/'transport.json')
    monkeypatch.setattr(study,'AUDIT',tmp_path/'new_audit.json')
    monkeypatch.setattr(study,'endpoints_ready',lambda m:{'local':True,'remote148':True})
    values={
        'tb21_queue_'+study.PREVIOUS+'.json':dict(phase='terminal',pid=pid,rows=[]),
        'tb21_analysis_'+study.PREVIOUS+'.json':dict(planned=134,evidence_finalizable=True,
            registered_statistical_criteria_met=False,at='frozen-final-analysis'),
        'sampling_mechanism_audit_'+study.PREVIOUS+'.json':dict(terminal_checked=134,
            all_checked_consistent=True),
        'transport.json':dict(complete=True,offline=False,transport_qualified=True,
            all_wire_audits_consistent=True)}
    for name,value in values.items():(tmp_path/name).write_text(json.dumps(value))


def test_terminal_state_file_cannot_override_an_actually_live_primary_process(tmp_path,monkeypatch):
    gate_fixture(tmp_path,monkeypatch,os.getpid())
    result=study.launch_gate({})
    assert not result['previous_settled'] and not result['passed']


def test_all_gates_pass_then_a_real_mechanism_mismatch_stops_new_admissions(tmp_path,monkeypatch):
    gate_fixture(tmp_path,monkeypatch,None)
    assert study.launch_gate({})['passed']
    study.AUDIT.write_text(json.dumps(dict(all_checked_consistent=False)))
    assert not study.launch_gate({})['passed']


def test_offline_transport_cannot_open_formal_trial_gate(tmp_path,monkeypatch):
    gate_fixture(tmp_path,monkeypatch,None)
    proof=json.loads(study.TRANSPORT.read_text())
    proof['offline']=True
    study.TRANSPORT.write_text(json.dumps(proof))
    result=study.launch_gate({})
    assert not result['real_transport_qualified'] and not result['passed']


def test_unknown_terminal_error_requires_final_negative_review_and_keeps_grade_unresolved(tmp_path,monkeypatch):
    gate_fixture(tmp_path,monkeypatch,None)
    path=tmp_path/('tb21_analysis_'+study.PREVIOUS+'.json')
    analysis=json.loads(path.read_text());analysis['evidence_finalizable']=False
    path.write_text(json.dumps(analysis))
    assert not study.launch_gate({})['passed']
    review=dict(conclusion='cannot_show_registered_positive_gain',analysis_at=analysis['at'],
        all_attempts_resources_cleanup_complete=True,mechanism_checked=134,
        all_mechanism_checks_consistent=True,optimistic_remaining_grades_cannot_pass=True)
    (tmp_path/'sampling_confirmation_negative_closure_round193_20261017.json').write_text(json.dumps(review))
    assert study.launch_gate({})['passed']
    assert json.loads(path.read_text())['evidence_finalizable'] is False


def test_negative_review_for_an_older_analysis_cannot_open_gate(tmp_path,monkeypatch):
    gate_fixture(tmp_path,monkeypatch,None)
    path=tmp_path/('tb21_analysis_'+study.PREVIOUS+'.json')
    analysis=json.loads(path.read_text());analysis['evidence_finalizable']=False
    path.write_text(json.dumps(analysis))
    review=dict(conclusion='cannot_show_registered_positive_gain',analysis_at='older-partial-analysis',
        all_attempts_resources_cleanup_complete=True,mechanism_checked=134,
        all_mechanism_checks_consistent=True,optimistic_remaining_grades_cannot_pass=True)
    (tmp_path/'sampling_confirmation_negative_closure_round193_20261017.json').write_text(json.dumps(review))
    assert not study.launch_gate({})['passed']
