import importlib.util
from pathlib import Path
from types import SimpleNamespace


spec = importlib.util.spec_from_file_location('prewarm425', Path(__file__).parents[1] / 'scripts/skills_environment_prewarm_round425.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_build_uses_original_environment_without_editing_it(tmp_path, monkeypatch):
    environment = tmp_path / 'task/environment'
    environment.mkdir(parents=True)
    dockerfile = environment / 'Dockerfile'
    source = 'FROM python:3.12-slim\nRUN pip install pandas\n'
    dockerfile.write_text(source)
    calls = []
    monkeypatch.setattr(module.subprocess, 'Popen', lambda command, **kwargs: calls.append((command, kwargs)) or SimpleNamespace(wait=lambda **kwargs: 0))
    runtime=tmp_path / 'runtime'
    (runtime/'persistent-build525/task').mkdir(parents=True)
    assert module.build_worker(environment, runtime) == 0
    assert calls[0][0][-1] == str(environment)
    assert calls[0][0][:3] == ['docker', 'build', '--progress=plain']
    assert dockerfile.read_text() == source


def test_original_cli_receives_exact_arguments_after_warmup(monkeypatch, tmp_path):
    args = ['eval', 'run', '--tasks-dir', str(tmp_path), '--agent', 'claude-agent-acp', '--concurrency', '1']
    monkeypatch.setattr(module.sys, 'argv', ['bench', *args])
    monkeypatch.setattr(module, 'task_environment', lambda argv: tmp_path)
    monkeypatch.setattr(module, 'prewarm', lambda env: 0)
    calls = []
    monkeypatch.setattr(module.os, 'execv', lambda executable, argv: calls.append((executable, argv)))
    module.main()
    assert calls == [(str(module.BENCH), [str(module.BENCH), *args])]


def test_failed_environment_does_not_start_official_eval(monkeypatch, tmp_path):
    monkeypatch.setattr(module.sys, 'argv', ['bench', 'eval', 'run'])
    monkeypatch.setattr(module, 'task_environment', lambda argv: tmp_path)
    monkeypatch.setattr(module, 'prewarm', lambda env: 75)
    calls = []
    monkeypatch.setattr(module.os, 'execv', lambda *args: calls.append(args))
    assert module.main() == 75
    assert not calls
