import json
import os

from scripts import sampling_feedback_confirmation_round235 as confirmation


def write_screen(art,index,successes,complete=True,missing=None):
    tag,primary=confirmation.SCREENS[index]
    arms=[primary,'native_stats','code_recipe','ablation']
    records=[dict(task=str(i),arm=arm,endpoint='remote',phase='terminal',
        resources=True,cleanup=True,valid=True,reward=int(i<successes.get(arm,0)),exception=None)
        for arm in arms for i in range(16)]
    if missing:
        arm,task,error=missing
        row=next(r for r in records if r['arm']==arm and r['task']==str(task))
        row.update(valid=False,reward=None,exception=error)
    values={
        'analysis':dict(attempts_complete=complete,records=records),
        'manifest':dict(tasks=[str(i) for i in range(16)],source_snapshot='fixture-source'),
        'queue':dict(rows=[dict(pid=None,phase='driver_terminal') for _ in records]),
    }
    for kind,value in values.items():
        (art/('tb21_'+kind+'_'+tag+'.json')).write_text(json.dumps(value))
    (art/('sampling_mechanism_audit_'+tag+'.json')).write_text(json.dumps(
        dict(terminal_checked=64,all_checked_consistent=True)))


def test_no_partial_candidate_and_no_early_confirmation(tmp_path,monkeypatch):
    monkeypatch.setattr(confirmation,'ART',tmp_path)
    write_screen(tmp_path,0,dict(screen_feedback_recipe=9,native_stats=5,code_recipe=5))
    write_screen(tmp_path,1,dict(native_screen_feedback_recipe=11,native_stats=7,code_recipe=5),complete=False)
    assert confirmation.select_development_candidate()['selected'] is None
    write_screen(tmp_path,1,dict(native_screen_feedback_recipe=11,native_stats=7,code_recipe=5))
    selected=confirmation.select_development_candidate()['selected']
    assert selected['candidate']=='native_screen_feedback_recipe'
    assert selected['adverse_net_versus_native']==4


def test_only_full_progress_candidate_after_both_prior_negatives(tmp_path,monkeypatch):
    monkeypatch.setattr(confirmation,'ART',tmp_path)
    write_screen(tmp_path,0,dict(screen_feedback_recipe=8,native_stats=8,code_recipe=7))
    write_screen(tmp_path,1,dict(native_screen_feedback_recipe=8,native_stats=7,code_recipe=8))
    write_screen(tmp_path,2,dict(native_public_progress=10,native_stats=8,code_recipe=8))
    assert confirmation.select_development_candidate()['selected']['candidate']=='native_public_progress'


def test_unknowns_keep_original_exception_and_adverse_bounds(tmp_path,monkeypatch):
    monkeypatch.setattr(confirmation,'ART',tmp_path)
    scores=dict(native_screen_feedback_recipe=9,native_stats=7,code_recipe=7)
    write_screen(tmp_path,1,scores,missing=('native_screen_feedback_recipe',0,'VerifierTimeoutError'))
    assert confirmation.screen_evidence(*confirmation.SCREENS[1])['status']=='eligible'
    scores['native_screen_feedback_recipe']=8
    write_screen(tmp_path,1,scores,missing=('native_screen_feedback_recipe',0,'VerifierTimeoutError'))
    assert confirmation.screen_evidence(*confirmation.SCREENS[1])['status']=='unresolved_scores'
    write_screen(tmp_path,1,scores,missing=('native_screen_feedback_recipe',0,'RuntimeError'))
    assert confirmation.screen_evidence(*confirmation.SCREENS[1])['status']=='missing_grade_review'


def test_confirmation_waits_for_real_process_death_and_shares_four_actor_capacity(tmp_path,monkeypatch):
    monkeypatch.setattr(confirmation,'ART',tmp_path)
    monkeypatch.setattr(confirmation,'AUDIT',tmp_path/'confirmation_audit.json')
    monkeypatch.setattr(confirmation,'endpoints_ready',lambda m:{'http://host:1234/v1':True})
    monkeypatch.setattr(confirmation,'snapshot',lambda:dict(reservations=[
        dict(endpoint='host:1234',owner_pid=-1,slots=1)]))
    tag=confirmation.SCREENS[2][0]
    endpoint='http://host:1234/v1'
    def save(kind,value):(tmp_path/('tb21_'+kind+'_'+tag+'.json')).write_text(json.dumps(value))
    def queue(pid):save('queue',dict(rows=[dict(task='t',arm='native_public_progress',
        endpoint=endpoint,phase='driver_terminal',pid=pid)]))
    save('analysis',dict(attempts_complete=False,records=[dict(task='t',arm='native_public_progress',
        phase='terminal',resources=True,cleanup=True)]))
    (tmp_path/('sampling_mechanism_audit_'+tag+'.json')).write_text(json.dumps(dict(static_records=[
        dict(task='t',arm='native_public_progress',all_checked_consistent=True)])))
    priority=tmp_path/'native_public_progress_start_gate_round226_20261017.json'
    priority.write_text(json.dumps(dict(previous_confirmation_priority=True)))
    manifest=dict(development_tag=confirmation.SCREENS[1][0],rows=[dict(endpoint=endpoint)])
    own=dict(rows=[])
    queue(os.getpid())
    assert confirmation.endpoint_admission(manifest,own)[endpoint]==0
    queue(None)
    assert confirmation.endpoint_admission(manifest,own)[endpoint]==3
    priority.write_text(json.dumps(dict(previous_confirmation_priority=False)))
    assert confirmation.endpoint_admission(manifest,own)[endpoint]==0
