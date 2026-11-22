from pathlib import Path
from scripts import day_queue_round387 as queue


def test_methods_precede_controls_and_baselines_and_roles_use_disjoint_seeds():
    plans = [queue.build_plan(role, '2026-10-27T14:40:00+00:00') for role in ('local', 'newnode')]
    for plan in plans:
        essential = [j for j in plan['jobs'] if not j['reserve']]
        phases = [j['phase'] for j in essential]
        assert phases == sorted(phases, key={'methods':0, 'controls':1, 'baselines':2}.get)
        assert len({j['id'] for j in plan['jobs']}) == len(plan['jobs'])
        assert len({j['gateway_port'] for j in plan['jobs']}) == len(plan['jobs'])
        assert sum(j['phase'] == 'baselines' for j in essential) == 3
        assert all(queue.command(plan, j)[queue.command(plan, j).index('--concurrency')+1] == '12' for j in essential)
    assert {j['seed'] for j in plans[0]['jobs']}.isdisjoint({j['seed'] for j in plans[1]['jobs']})


def test_overlap_only_at_tail(tmp_path, monkeypatch):
    job = dict(directory=str(tmp_path), id='a')
    folder = queue.folder(job)
    queue.write(folder/'progress.json', dict(completed_scenarios=15))
    assert not queue.can_overlap([job])
    queue.write(folder/'progress.json', dict(completed_scenarios=16))
    assert queue.can_overlap([job])
    queue.write(folder/'terminal.json', dict(phase='finished', completed_units=19))
    assert queue.complete(job)


def test_reserve_jobs_have_fresh_comparable_controls():
    for role in ('local', 'newnode'):
        plan = queue.build_plan(role, '2026-10-27T14:40:00+00:00')
        reserve_seeds = {j['seed'] for j in plan['jobs'] if j['reserve']}
        for seed in reserve_seeds:
            assert any(j['policy'] == 'fixed_explore' and j['seed'] == seed and not j['reserve'] for j in plan['jobs'])


def test_current_queue_summary_starts_armed_continuation_once(tmp_path, monkeypatch):
    import io
    import json
    from types import SimpleNamespace
    from scripts import report_gated_recovery_round384 as report
    root = tmp_path/'project/artifacts/gated_recovery_round384_20261026'
    root.mkdir(parents=True)
    destination = root.parent/'day_queue_round387_20261026/newnode'
    destination.mkdir(parents=True)
    (destination/'autostart.json').write_text('{}')
    class Opener:
        def open(self, *args, **kwargs):
            return io.BytesIO(json.dumps(dict(model_path='/models/Qwen3.5-35B-A3B')).encode())
    calls = []
    def spawn(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(pid=42)
    monkeypatch.setattr(report, 'ROOT', root)
    monkeypatch.setattr(report.urllib.request, 'build_opener', lambda *args: Opener())
    monkeypatch.setattr(report.subprocess, 'Popen', spawn)
    report.start_requested_continuation()
    report.start_requested_continuation()
    assert len(calls) == 1
    assert calls[0][-2:] == ['--role', 'newnode']
    assert calls[0][1] == str(tmp_path/'project/scripts/day_queue_round387.py')
