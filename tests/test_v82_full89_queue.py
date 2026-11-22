import json
from pathlib import Path

from scripts import run_tb21_v82_full89 as full


def setup(monkeypatch, tmp_path):
    (tmp_path/'artifacts').mkdir()
    original = json.loads(full.PILOT.read_text())
    pilot = tmp_path/'pilot.json'
    pilot.write_text(json.dumps(original))
    monkeypatch.setattr(full, 'ROOT', tmp_path)
    monkeypatch.setattr(full, 'PILOT', pilot)
    monkeypatch.setattr(full, 'MANIFEST', tmp_path/'manifest.json')
    return original


def test_full_plan_covers_89_tasks_per_arm_and_preserves_the_frozen_configs(monkeypatch, tmp_path):
    pilot = setup(monkeypatch, tmp_path)
    manifest = full.prepare()
    assert manifest['total_trials'] == 267
    assert manifest['expected_reused_trials'] == 24
    assert manifest['expected_new_trials'] == 243
    assert manifest['source_snapshot'] == pilot['source_snapshot']
    for arm in full.ARMS:
        cells = [c for c in manifest['cells'] if c['arm'] == arm]
        added = [t for c in cells for t in c['tasks']]
        reused = manifest['reserved_pilot_tasks'][arm]
        assert len(added) == len(set(added)) == 81
        assert set(added).isdisjoint(reused)
        assert sorted(added+reused) == manifest['full_tasks']
        for cell in cells:
            config = json.loads(Path(cell['config']).read_text())
            previous = next(c for c in pilot['cells'] if c['arm'] == arm and c['host'] == cell['host'])
            old = json.loads(Path(previous['config']).read_text())
            assert config['agents'][0]['kwargs'] == old['agents'][0]['kwargs']
            assert config['environment'] == old['environment']
            assert cell['seed'] == previous['seed']
    for task in manifest['full_tasks']:
        owners = {(c['host'],c['seed']) for c in manifest['cells'] if task in c['tasks']}
        assert len(owners) <= 1


def test_queue_waits_for_pending_controls_and_for_existing_workers_to_exit(monkeypatch):
    monkeypatch.setattr(full, 'alive', lambda pid: pid == 10)
    pilot = dict(cells=[dict(status='finished',pid=None),dict(status='prepared',pid=None)], old_workers=[])
    assert not full.pilot_settled(pilot)
    pilot['cells'][1].update(status='finished',pid=10)
    assert not full.pilot_settled(pilot)
    pilot['cells'][1]['pid'] = None
    assert full.pilot_settled(pilot)


def test_missing_pilot_results_are_refilled_on_the_original_host_without_repeating_completed_tasks(monkeypatch, tmp_path):
    pilot = setup(monkeypatch, tmp_path)
    manifest = full.prepare()
    for cell in pilot['cells']:
        job = tmp_path/f"pilot-{cell['host']}-{cell['arm']}"
        cell.update(job=str(job), status='stopped_incomplete', pid=None)
        # Leave the first task without a result; the other three are reusable.
        for task in cell['tasks'][1:]:
            path = job/task/'result.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(task=task)))
    full.PILOT.write_text(json.dumps(pilot))
    monkeypatch.setattr(full, 'result_metadata', lambda path: json.loads(path.read_text()))
    full.finalize(manifest, pilot)
    assert manifest['finalized']
    assert manifest['reused_trials'] == 18
    assert manifest['new_trials'] == 249
    for previous in pilot['cells']:
        missing = previous['tasks'][0]
        cells = [c for c in manifest['cells'] if c['arm'] == previous['arm']]
        owners = [c for c in cells if missing in c['tasks']]
        assert len(owners) == 1 and owners[0]['host'] == previous['host']
        tasks = [t for c in cells for t in c['tasks']]
        assert len(tasks) == len(set(tasks)) == 83
        assert set(tasks).isdisjoint(previous['tasks'][1:])


def test_finished_host_can_start_while_other_host_waits_and_finalization_keeps_existing_workers(monkeypatch, tmp_path):
    pilot = setup(monkeypatch, tmp_path)
    manifest = full.prepare()
    for cell in pilot['cells']:
        cell.update(status='finished' if cell['host'] == 152 else 'running', pid=None)
        job = tmp_path/f"pilot-{cell['host']}-{cell['arm']}"
        cell['job'] = str(job)
        for task in cell['tasks']:
            path = job/task/'result.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(task=task)))
    full.PILOT.write_text(json.dumps(pilot))
    monkeypatch.setattr(full, 'alive', lambda pid: False)
    monkeypatch.setattr(full, 'result_metadata', lambda path: json.loads(path.read_text()))
    assert full.pilot_settled(pilot, 152)
    assert not full.pilot_settled(pilot, 145)
    full.finalize(manifest, pilot, 152)
    assert manifest['finalized_hosts'] == [152] and not manifest['finalized']
    running = next(c for c in manifest['cells'] if c['host'] == 152)
    running.update(status='running', pid=123)
    full.finalize(manifest, pilot, 145)
    assert manifest['finalized'] and manifest['reused_trials'] == 24
    assert next(c for c in manifest['cells'] if c['job'] == running['job'])['pid'] == 123
