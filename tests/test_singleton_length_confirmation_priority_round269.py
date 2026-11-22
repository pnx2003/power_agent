import ast
import json
import os
from pathlib import Path

from scripts import sampling_feedback_confirmation_round235 as confirmation
from test_feedback_confirmation_round235 import write_screen


def prior_negatives(art):
    write_screen(art,0,dict(screen_feedback_recipe=8,native_stats=8,code_recipe=7))
    write_screen(art,1,dict(native_screen_feedback_recipe=8,native_stats=7,code_recipe=8))
    write_screen(art,2,dict(native_public_progress=7,native_stats=9,code_recipe=8))
    write_screen(art,3,dict(length_thought_native=8,native_stats=8,code_recipe=9))


def test_only_full_singleton_candidate_after_all_prior_negatives(tmp_path,monkeypatch):
    monkeypatch.setattr(confirmation,'ART',tmp_path);prior_negatives(tmp_path)
    scores=dict(singleton_length_thought_native=11,native_stats=8,code_recipe=8)
    write_screen(tmp_path,4,scores,complete=False)
    assert confirmation.select_development_candidate()['selected'] is None
    write_screen(tmp_path,4,scores)
    assert confirmation.select_development_candidate()['selected']['candidate']=='singleton_length_thought_native'
    write_screen(tmp_path,3,dict(length_thought_native=11,native_stats=8,code_recipe=8))
    assert confirmation.select_development_candidate()['selected']['candidate']=='length_thought_native'


def test_singleton_cannot_skip_incomplete_prior_or_missing_grade_review(tmp_path,monkeypatch):
    monkeypatch.setattr(confirmation,'ART',tmp_path);prior_negatives(tmp_path)
    write_screen(tmp_path,4,dict(singleton_length_thought_native=11,native_stats=8,code_recipe=8))
    write_screen(tmp_path,3,dict(length_thought_native=8,native_stats=8,code_recipe=9),complete=False)
    assert confirmation.select_development_candidate()['selected'] is None
    write_screen(tmp_path,3,dict(length_thought_native=9,native_stats=8,code_recipe=8),
                 missing=('length_thought_native',0,'RuntimeError'))
    assert confirmation.select_development_candidate()['status']=='missing_grade_review'


def test_new_successor_requires_its_own_ack_death_cleanup_and_audit(tmp_path,monkeypatch):
    monkeypatch.setattr(confirmation,'ART',tmp_path);tag=confirmation.SCREENS[4][0];endpoint='http://host:1234/v1'
    def save(name,data):(tmp_path/name).write_text(json.dumps(data))
    queue=dict(pid=os.getpid(),phase='running',previous_confirmation_pause_acknowledged=False,
        rows=[dict(task='t',arm='singleton_length_thought_native',endpoint=endpoint,phase='driver_started',pid=os.getpid())])
    save(f'tb21_queue_{tag}.json',queue)
    save('singleton_length_start_gate_round269_20261017.json',dict(previous_confirmation_priority=True))
    analysis=dict(records=[dict(task='t',arm='singleton_length_thought_native',phase='terminal',resources=True,cleanup=True)])
    audit=dict(static_records=[dict(task='t',arm='singleton_length_thought_native',all_checked_consistent=True)])
    save(f'tb21_analysis_{tag}.json',analysis);save(f'sampling_mechanism_audit_{tag}.json',audit)
    assert not confirmation.successor_drained(endpoint)
    queue['previous_confirmation_pause_acknowledged']=True;save(f'tb21_queue_{tag}.json',queue)
    assert not confirmation.successor_drained(endpoint)
    queue['rows'][0]['pid']=None;save(f'tb21_queue_{tag}.json',queue)
    analysis['records'][0]['cleanup']=False;save(f'tb21_analysis_{tag}.json',analysis)
    assert not confirmation.successor_drained(endpoint)
    analysis['records'][0]['cleanup']=True;save(f'tb21_analysis_{tag}.json',analysis)
    assert confirmation.successor_drained(endpoint)


def test_final_confirmation_statistics_source_is_unchanged():
    before=Path('artifacts/singleton_length_priority_integration_round269_20261017/before235.py').read_text()
    after=Path('scripts/sampling_feedback_confirmation_round235.py').read_text()
    def segment(source):
        tree=ast.parse(source)
        return ast.get_source_segment(source,next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='analyze'))
    assert segment(before)==segment(after)
