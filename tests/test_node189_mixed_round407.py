import json
from types import SimpleNamespace

import pytest
from scripts import queue_node189_mixed_round407 as queue


class StopLoop(Exception):
    pass


def configure(tmp_path,monkeypatch,predecessors):
    (tmp_path/'node189').mkdir()
    jobs=[dict(id=policy,role='node189',policy=policy,benchmark=bench,seed=111,
               priority='ablation',estimated_hours=1,reserve_group=None)
          for policy,bench in [('skill_a','skillsbench'),('claw_a','clawarena'),
                               ('skill_b','skillsbench'),('claw_b','clawarena')]]
    monkeypatch.setattr(queue.shared,'RUN',tmp_path)
    monkeypatch.setattr(queue.shared,'prepare',lambda:dict(jobs=jobs))
    monkeypatch.setattr(queue.shared,'environment',lambda role:{})
    monkeypatch.setattr(queue.shared,'model_state',lambda endpoint:dict(ready=True,requests=12))
    monkeypatch.setattr(queue.shared,'existing_experiments',lambda:predecessors)
    monkeypatch.setattr(queue.shared,'complete',lambda job:False)
    monkeypatch.setattr(queue.shared,'job_busy',lambda job:False)
    monkeypatch.setattr(queue.shared,'command',lambda job,endpoint:['fake',job['id']])
    monkeypatch.setattr(queue.time,'sleep',lambda seconds:(_ for _ in ()).throw(StopLoop()))


def test_mix_starts_three_types_without_waiting_for_persistent_requests(tmp_path,monkeypatch):
    configure(tmp_path,monkeypatch,[])
    calls=[]
    def launch(command,**kwargs):
        calls.append(command);return SimpleNamespace(pid=900000+len(calls))
    monkeypatch.setattr(queue.subprocess,'Popen',launch)
    with pytest.raises(StopLoop):queue.run('http://example')
    state=json.loads((tmp_path/'node189/status.json').read_text())
    assert len(state['active_jobs'])==3
    assert [c[1] for c in calls]==['skill_a','claw_a','skill_b']
    assert state['concurrency']==12


def test_old_experiment_still_blocks_new_groups(tmp_path,monkeypatch):
    configure(tmp_path,monkeypatch,[dict(pid=999999,scripts=['old_experiment.py'])])
    def forbidden(*args,**kwargs):raise AssertionError('Old experiments have not drained')
    monkeypatch.setattr(queue.subprocess,'Popen',forbidden)
    with pytest.raises(StopLoop):queue.run('http://example')
    state=json.loads((tmp_path/'node189/status.json').read_text())
    assert state['phase']=='waiting_for_existing_experiments'
    assert state['budget_clock_started'] is False
