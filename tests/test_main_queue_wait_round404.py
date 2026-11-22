import json
import sys

import pytest
from scripts import queue_main_ablation_round404 as queue


def test_189_waits_for_existing_controller(tmp_path,monkeypatch):
    monkeypatch.setattr(queue,'RUN',tmp_path)
    monkeypatch.setattr(queue,'prepare',lambda:dict(jobs=[]))
    monkeypatch.setattr(queue,'existing_experiments',lambda:[dict(pid=12345,scripts=['existing_experiment.py'])])
    monkeypatch.setattr(queue,'external_gpu_processes',lambda:[])
    monkeypatch.setattr(queue,'model_state',lambda endpoint:dict(ready=True,requests=0))
    monkeypatch.setattr(sys,'argv',['queue','--role','node189','--once'])
    def forbidden(*args,**kwargs):raise AssertionError('A new experiment started before predecessors drained')
    monkeypatch.setattr(queue.subprocess,'Popen',forbidden)
    queue.main()
    state=json.loads((tmp_path/'node189/status.json').read_text())
    assert state['phase']=='waiting_for_existing_experiments'
    assert state['budget_clock_started'] is False


def test_189_starts_with_persistent_gpu_service_and_no_predecessors(tmp_path,monkeypatch):
    monkeypatch.setattr(queue,'RUN',tmp_path)
    monkeypatch.setattr(queue,'prepare',lambda:dict(jobs=[]))
    monkeypatch.setattr(queue,'existing_experiments',lambda:[])
    def forbidden():raise AssertionError('Persistent GPU processes must not gate the queue')
    monkeypatch.setattr(queue,'external_gpu_processes',forbidden)
    monkeypatch.setattr(queue,'model_state',lambda endpoint:dict(ready=True,requests=1))
    monkeypatch.setattr(sys,'argv',['queue','--role','node189','--once'])
    queue.main()
    assert (tmp_path/'node189/inspection.json').exists()
