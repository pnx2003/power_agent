import json
import os

from scripts import tb21_native_feedback_screen_round215 as study


def records(scores):
    return [dict(task=str(i),arm=arm,reward=value,valid=value is not None)
            for arm,values in scores.items()for i,value in enumerate(values)]


def test_only_native_default_candidate_and_strict_control_improvement():
    rows=records(dict(native_stats=[1,0,0],code_recipe=[1,1,0],
        screen_feedback_recipe=[1,1,1],native_screen_feedback_recipe=[1,1,0]))
    assert study.selection(rows,True)['status']=='invariant_no_candidate'
    rows[-1]['reward']=1
    assert study.selection(rows,False)['candidate']is None
    assert study.selection(rows,True)['candidate']==study.PRIMARY


def test_unknown_reference_must_be_bounded_without_filling_grade():
    rows=records(dict(native_stats=[0,0,0],code_recipe=[1,None,0],
        screen_feedback_recipe=[1,1,1],native_screen_feedback_recipe=[1,1,0]))
    assert study.selection(rows,True)['status']=='unresolved_missing_scores'
    rows[-1]['reward']=1
    assert study.selection(rows,True)['candidate']==study.PRIMARY


def test_parallel_admission_needs_endpoint_drain_and_released_diagnostic(tmp_path,monkeypatch):
    monkeypatch.setattr(study,'ART',tmp_path)
    monkeypatch.setattr(study,'TRANSPORT',tmp_path/'transport.json')
    monkeypatch.setattr(study,'AUDIT',tmp_path/'new_audit.json')
    monkeypatch.setattr(study,'endpoints_ready',lambda m:{r['endpoint']:True for r in m['rows']})
    rows=[dict(task=e,arm='screen_feedback_recipe',endpoint=e,phase='driver_terminal',
               pid=os.getpid()if e=='local'else None)for e in ['local','remote']]
    def save(name,value):(tmp_path/name).write_text(json.dumps(value))
    save('tb21_queue_'+study.PREVIOUS+'.json',dict(rows=rows))
    save('tb21_analysis_'+study.PREVIOUS+'.json',dict(selection=dict(status='invariant_candidate'),
        records=[dict(task=e,arm='screen_feedback_recipe',phase='terminal',resources=True,cleanup=True)
                 for e in ['local','remote']]))
    save('sampling_mechanism_audit_'+study.PREVIOUS+'.json',dict(static_records=[
        dict(task=e,arm='screen_feedback_recipe',all_checked_consistent=True)for e in ['local','remote']]))
    proof={e:dict(qualified=True,offline=False,signal_wire_densities_and_charge_consistent=True,
                  diagnostic_actor_released=True)for e in ['local','remote']}
    study.TRANSPORT.write_text(json.dumps(proof))
    manifest=dict(rows=[dict(endpoint=e)for e in ['local','remote']])
    gate=study.launch_gate(manifest)
    assert gate['endpoint_admission']==dict(local=False,remote=True)
    assert gate['previous_method_selected'] and not gate['global_previous_futility_required']
    proof['remote']['diagnostic_actor_released']=False
    study.TRANSPORT.write_text(json.dumps(proof))
    assert not study.launch_gate(manifest)['passed']
    proof['remote']['diagnostic_actor_released']=True
    study.TRANSPORT.write_text(json.dumps(proof))
    study.AUDIT.write_text(json.dumps(dict(all_checked_consistent=False)))
    assert not study.launch_gate(manifest)['passed']
