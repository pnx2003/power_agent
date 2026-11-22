import json
import os

from scripts import tb21_native_public_progress_screen_round226 as study


def test_only_progress_candidate_must_strictly_exceed_both_fresh_controls():
    def rows(candidate):
        scores = dict(native_stats=[1,0,0],code_recipe=[1,1,0],
            native_screen_feedback_recipe=[1,1,1],native_public_progress=candidate)
        return [dict(task=str(i),arm=arm,reward=v,valid=v is not None)
                for arm,values in scores.items() for i,v in enumerate(values)]
    assert len(set(study.ARMS)) == 4
    assert study.selection(rows([1,1,0]),True)['candidate'] is None
    assert study.selection(rows([1,1,1]),False)['candidate'] is None
    assert study.selection(rows([1,1,1]),True)['candidate'] == 'native_public_progress'
    unknown = rows([1,1,None])
    assert study.selection(unknown,True)['candidate'] is None


def test_both_prior_methods_need_favorable_bound_impossibility(tmp_path,monkeypatch):
    monkeypatch.setattr(study,'ART',tmp_path)
    names = [('qwen35_screen_feedback_screen_round206_20261017','screen_feedback_recipe'),
             ('qwen35_native_feedback_screen_round215_20261017','native_screen_feedback_recipe')]
    def save(index,upper,native,code):
        tag,arm=names[index]
        (tmp_path/('tb21_analysis_'+tag+'.json')).write_text(json.dumps(dict(selection=dict(
            bounds={arm:dict(upper=upper),'native_stats':dict(lower=native),'code_recipe':dict(lower=code)}))))
    save(0,10,10,9)
    save(1,9,8,8)
    assert not study.previous_methods_cannot_advance()
    save(1,8,8,7)
    assert study.previous_methods_cannot_advance()
    save(0,11,10,9)
    assert not study.previous_methods_cannot_advance()


def test_existing_confirmation_priority_starts_after_both_studies_complete(tmp_path,monkeypatch):
    monkeypatch.setattr(study,'ART',tmp_path)
    tags=['qwen35_screen_feedback_screen_round206_20261017',
          'qwen35_native_feedback_screen_round215_20261017']
    def save(index,complete,status):
        (tmp_path/('tb21_analysis_'+tags[index]+'.json')).write_text(json.dumps(
            dict(attempts_complete=complete,selection=dict(status=status))))
    save(0,True,'invariant_candidate')
    save(1,False,'waiting_complete_development')
    assert not study.previous_candidates_have_priority()
    save(1,True,'invariant_no_candidate')
    assert study.previous_candidates_have_priority()
    save(0,True,'invariant_no_candidate')
    assert not study.previous_candidates_have_priority()


def test_admission_requires_actual_endpoint_drain_and_both_qualifications(tmp_path,monkeypatch):
    monkeypatch.setattr(study,'ART',tmp_path)
    monkeypatch.setattr(study,'TRANSPORT',tmp_path/'transport.json')
    monkeypatch.setattr(study,'AUDIT',tmp_path/'new_audit.json')
    monkeypatch.setattr(study,'endpoints_ready',lambda m:{r['endpoint']:True for r in m['rows']})
    monkeypatch.setattr(study,'previous_methods_cannot_advance',lambda:False)
    monkeypatch.setattr(study,'previous_candidates_have_priority',lambda:True)
    def save(path,value):path.write_text(json.dumps(value))
    rows=[dict(task=e,arm='native_screen_feedback_recipe',endpoint=e,phase='driver_terminal',
               pid=os.getpid() if e=='local' else None) for e in ['local','remote']]
    save(tmp_path/('tb21_queue_'+study.PREVIOUS+'.json'),dict(rows=rows))
    save(tmp_path/('tb21_analysis_'+study.PREVIOUS+'.json'),dict(selection=dict(status='invariant_no_candidate'),
        records=[dict(task=e,arm='native_screen_feedback_recipe',phase='terminal',resources=True,cleanup=True)
                 for e in ['local','remote']]))
    save(tmp_path/('sampling_mechanism_audit_'+study.PREVIOUS+'.json'),dict(static_records=[
        dict(task=e,arm='native_screen_feedback_recipe',all_checked_consistent=True) for e in ['local','remote']]))
    proof={e:dict(qualified=True,offline=False,signal_wire_densities_and_charge_consistent=True,
                  diagnostic_actor_released=True) for e in ['local','remote']}
    save(study.TRANSPORT,proof)
    cpu=tmp_path/'native_public_progress_audit_round225_20261017/result.json'
    cpu.parent.mkdir()
    save(cpu,dict(complete=True,independent_request_audit_consistent=True))
    manifest=dict(rows=[dict(endpoint=e) for e in ['local','remote']])
    assert not study.launch_gate(manifest)['passed']
    monkeypatch.setattr(study,'previous_candidates_have_priority',lambda:False)
    assert study.launch_gate(manifest)['endpoint_admission'] == dict(local=False,remote=True)
    save(cpu,dict(complete=True,independent_request_audit_consistent=False))
    assert not study.launch_gate(manifest)['passed']
    save(cpu,dict(complete=True,independent_request_audit_consistent=True))
    proof['remote']['diagnostic_actor_released']=False
    save(study.TRANSPORT,proof)
    assert not study.launch_gate(manifest)['passed']
    proof['remote']['diagnostic_actor_released']=True
    save(study.TRANSPORT,proof)
    priority=tmp_path/'feedback_tie_validation_priority_round240_20261017.json'
    save(priority,dict(approved=True,validation_tag='qwen35_feedback_tie_validation_round240_20261017'))
    assert not study.launch_gate(manifest)['passed']
    save(priority,dict(approved=False,validation_tag='qwen35_feedback_tie_validation_round240_20261017'))
    assert study.launch_gate(manifest)['endpoint_admission']['remote']
    save(study.AUDIT,dict(all_checked_consistent=False))
    assert not study.launch_gate(manifest)['passed']
