import fcntl

from scripts.guard_day_queue_round388 import action, coordinator_busy


def test_real_coordinator_lock_prevents_duplicate_launch(tmp_path):
    path = tmp_path/'coordinator.lock'
    assert not coordinator_busy(path)
    with path.open('a') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert coordinator_busy(path)
        assert action(True, {}, False) == 'monitor_existing_coordinator'
    assert not coordinator_busy(path)


def test_missing_or_dead_coordinator_is_resumed():
    assert action(False, {}, False) == 'start_or_resume_coordinator'
    assert action(False, dict(phase='running'), False) == 'start_or_resume_coordinator'
    assert action(False, dict(phase='waiting_for_existing_node_queue'), False) == 'start_or_resume_coordinator'


def test_live_waiting_coordinator_and_completed_jobs_are_preserved():
    assert action(True, dict(phase='waiting_for_existing_node_queue'), False) == 'monitor_existing_coordinator'
    assert action(False, dict(phase='complete'), True) == 'finished'
    assert action(False, dict(phase='queue_exhausted_before_horizon'), False) == 'allocated_queue_exhausted'


def test_day_queue_duplicate_entry_returns_without_launching(tmp_path, monkeypatch, capsys):
    from scripts import day_queue_round387 as queue
    monkeypatch.setattr(queue, 'RUN', tmp_path)
    directory = tmp_path/'newnode'
    directory.mkdir()
    (directory/'plan.json').write_text('{}')
    with (directory/'coordinator.lock').open('a') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue.run('newnode')
    assert 'already has a coordinator' in capsys.readouterr().out
    assert not (directory/'state.json').exists()
