import json
from pathlib import Path
from types import SimpleNamespace

from power_agent import skills_image_round430 as images


def test_selected_image_and_task_coverage_share_one_config(tmp_path, monkeypatch):
    path = tmp_path / 'selection.json'
    monkeypatch.setattr(images, 'CONFIG', path)
    assert images.selection()[0] == images.LEGACY_IMAGE
    path.write_text(json.dumps(dict(image_id='new-image', cached_tasks=['energy-market-pricing'])))
    assert images.selection() == ('new-image', frozenset({'energy-market-pricing'}))


def test_prebuilt_environment_is_selected_before_official_run(tmp_path, monkeypatch):
    from power_agent import skills_cached_image_round394 as cached
    writes = []
    row = dict(task='energy-market-pricing', arm='thought05', agent_timeout_sec=3600)
    monkeypatch.setattr(cached, 'TASKS', frozenset({row['task']}))
    monkeypatch.setattr(cached, 'session_image', lambda _: 'new-image')
    def write(path, text):
        writes.append((path, text))
        return SimpleNamespace(success=True)
    session = SimpleNamespace(session_id='vm', file_system=SimpleNamespace(write_file=write))
    def run(session, actual, attempt):
        assert actual is row and actual['agent_timeout_sec'] == 3600
        assert writes[-1][1] == 'FROM local/skillsbench-energy-market-pricing:latest\n'
        return dict(valid=True, reward=0.)
    base = SimpleNamespace(D=tmp_path, command=lambda *a: '', run_task=run)
    cached.install(base)
    result = base.run_task(session, row, 1)
    assert result['valid'] and result['reward'] == 0.
    assert result['cached_image_round394']['image_id'] == 'new-image'


def test_old_vm_without_new_cache_builds_original_environment(tmp_path, monkeypatch):
    from power_agent import skills_cached_image_round394 as cached
    row = dict(task='energy-market-pricing', arm='thought05')
    monkeypatch.setattr(cached, 'TASKS', frozenset({row['task']}))
    def missing(*args):
        raise RuntimeError('cached image absent')
    calls = []
    base = SimpleNamespace(D=tmp_path, command=missing,
        run_task=lambda *args: calls.append(args) or dict(valid=True, reward=1.))
    cached.install(base)
    session = SimpleNamespace(session_id='old-vm')
    assert base.run_task(session, row, 1)['reward'] == 1.
    assert calls == [(session, row, 1)]
