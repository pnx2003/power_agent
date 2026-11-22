import json
import os

from scripts import tb21_screen_feedback_screen_round206 as study


def records(scores):
    return [dict(task=str(i), arm=arm, reward=value, valid=value is not None)
            for arm, values in scores.items() for i, value in enumerate(values)]


def test_only_feedback_candidate_can_advance_and_code_tie_does_not_pass():
    data = records(dict(native_stats=[1, 0, 0], code_recipe=[1, 1, 0],
        general_recipe=[1, 1, 1], screen_feedback_recipe=[1, 1, 0]))
    assert study.selection(data, True)['status'] == 'invariant_no_candidate'
    data[-1]['reward'] = 1
    assert study.selection(data, False)['candidate'] is None
    assert study.selection(data, True)['candidate'] == study.PRIMARY


def test_unknown_control_cannot_be_assigned_a_favorable_official_grade():
    data = records(dict(native_stats=[0, 0, 0], code_recipe=[1, None, 0],
        general_recipe=[0, 0, 0], screen_feedback_recipe=[1, 1, 0]))
    assert study.selection(data, True)['status'] == 'unresolved_missing_scores'
    data[-1]['reward'] = 1
    assert study.selection(data, True)['candidate'] == study.PRIMARY


def test_previous_study_keeps_its_own_code_tie_admission_rule():
    bounds = dict(native_stats=dict(lower=8), code_recipe=dict(lower=9),
        native_thought_precise_action=dict(upper=9))
    assert not study.previous_candidate_impossible(bounds)
    bounds['native_thought_precise_action']['upper'] = 8
    assert study.previous_candidate_impossible(bounds)
    bounds['native_thought_precise_action']['upper'] = 9
    bounds['code_recipe']['lower'] = 10
    assert study.previous_candidate_impossible(bounds)


def test_gate_releases_only_drained_endpoint_after_real_qualification(tmp_path, monkeypatch):
    local, remote = 'local', 'remote'
    monkeypatch.setattr(study, 'ART', tmp_path)
    monkeypatch.setattr(study, 'TRANSPORT', tmp_path/'transport.json')
    monkeypatch.setattr(study, 'AUDIT', tmp_path/'new_audit.json')
    monkeypatch.setattr(study, 'endpoints_ready', lambda m: {r['endpoint']: True for r in m['rows']})
    rows = [dict(task=e, arm='native_stats', endpoint=e, phase='driver_terminal',
                 pid=os.getpid() if e == local else None) for e in [local, remote]]
    (tmp_path/('tb21_queue_'+study.PREVIOUS+'.json')).write_text(json.dumps(dict(rows=rows)))
    analysis = dict(records=[dict(task=e, arm='native_stats', phase='terminal', resources=True, cleanup=True)
                            for e in [local, remote]], selection=dict(status='waiting_complete_development',
        bounds=dict(native_stats=dict(lower=8), code_recipe=dict(lower=6), native_thought_precise_action=dict(upper=8))))
    old_path = tmp_path/('tb21_analysis_'+study.PREVIOUS+'.json')
    old_path.write_text(json.dumps(analysis))
    (tmp_path/('sampling_mechanism_audit_'+study.PREVIOUS+'.json')).write_text(json.dumps(dict(
        static_records=[dict(task=e, arm='native_stats', errors=[]) for e in [local, remote]], phase_records=[])))
    proof = {e: dict(qualified=True, offline=False, signal_wire_densities_and_charge_consistent=True,
                     diagnostic_actor_released=True) for e in [local, remote]}
    study.TRANSPORT.write_text(json.dumps(proof))
    manifest = dict(rows=[dict(endpoint=e) for e in [local, remote]])
    assert study.launch_gate(manifest)['endpoint_admission'] == {local: False, remote: True}
    proof[remote]['offline'] = True
    study.TRANSPORT.write_text(json.dumps(proof))
    assert not study.launch_gate(manifest)['passed']
    proof[remote]['offline'] = False
    study.TRANSPORT.write_text(json.dumps(proof))
    analysis['selection']['bounds']['native_thought_precise_action']['upper'] = 9
    old_path.write_text(json.dumps(analysis))
    assert not study.launch_gate(manifest)['passed']
