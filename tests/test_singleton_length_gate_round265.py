import json

from scripts import probe_singleton_length_round265 as probe


def fixture(art):
    api = 'http://109.22.128.148:18600/v1'
    rows = [dict(task=f'task{i//4}', arm=f'arm{i%4}', endpoint=api, phase='driver_terminal', pid=0) for i in range(32)]
    analysis = [dict(task=r['task'], arm=r['arm'], phase='terminal', resources=True, cleanup=True) for r in rows]
    audits = [dict(task=r['task'], arm=r['arm'], all_checked_consistent=True) for r in rows]
    def save():
        for prefix, body in [('tb21_queue', dict(rows=rows)), ('tb21_analysis', dict(records=analysis)),
                             ('sampling_mechanism_audit', dict(static_records=audits))]:
            (art/f'{prefix}_{probe.PREVIOUS}.json').write_text(json.dumps(body))
    return api, rows, analysis, audits, save


def test_only_actual_dead_complete_endpoint_with_all_audits_is_admitted(tmp_path, monkeypatch):
    api, rows, _, _, save = fixture(tmp_path)
    monkeypatch.setattr(probe, 'process_live', lambda pid:pid == 999)
    save()
    assert probe.endpoint_drained(api, tmp_path)
    rows[-1]['pid'] = 999;save()
    assert not probe.endpoint_drained(api, tmp_path)
    rows[-1]['pid'] = 0;rows[-1]['phase'] = 'driver_started';save()
    assert not probe.endpoint_drained(api, tmp_path)


def test_verifier_or_audit_lag_and_unfinished_cleanup_block_diagnostic(tmp_path):
    api, _, analysis, audits, save = fixture(tmp_path)
    analysis[-1]['phase'] = 'admitted';save()
    assert not probe.endpoint_drained(api, tmp_path)
    analysis[-1]['phase'] = 'terminal';analysis[-1]['cleanup'] = False;save()
    assert not probe.endpoint_drained(api, tmp_path)
    analysis[-1]['cleanup'] = True;audits.pop();save()
    assert not probe.endpoint_drained(api, tmp_path)


def test_partial_endpoint_population_cannot_look_fully_drained(tmp_path):
    api, rows, _, _, save = fixture(tmp_path)
    rows.pop();save()
    assert not probe.endpoint_drained(api, tmp_path)
