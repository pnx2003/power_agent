import json

import pytest

from scripts.prepare_tb21_bug_rerun import classify_trial, prepare


@pytest.mark.parametrize('reward', [0, 1])
def test_runtime_abort_is_selected_independently_of_reward(tmp_path, reward):
    result = dict(finished_at='2026-09-09', agent_result={'metadata': {
        'cumulative_mcmc_power': {'sampler_stop_reason': 'RuntimeError'}}},
        verifier_result={'rewards': {'reward': reward}})
    (tmp_path / 'result.json').write_text(json.dumps(result))
    assert classify_trial(tmp_path)[:2] == ('bug_rerun', ['sampler_runtime_abort'])


def test_normal_failure_is_not_selected_for_an_extra_attempt(tmp_path):
    result = dict(finished_at='2026-09-09', agent_result={'metadata': {
        'cumulative_mcmc_power': {'sampler_stop_reason': 'terminal'}}},
        verifier_result={'rewards': {'reward': 0}})
    (tmp_path / 'result.json').write_text(json.dumps(result))
    assert classify_trial(tmp_path)[:2] == ('retained', [])


def test_capped_parse_error_is_selected_even_after_success(tmp_path):
    (tmp_path / 'result.json').write_text(json.dumps({'finished_at': '2026-09-09'}))
    (tmp_path / 'agent').mkdir()
    event = dict(event='sample', completion_token_ids=[1, 2],
                 observation='Previous response had parsing errors: ERROR: Invalid JSON')
    (tmp_path / 'agent/cumulative_mcmc_events.jsonl').write_text(json.dumps(event) + '\n')
    assert classify_trial(tmp_path, max_tokens=2)[:2] == (
        'bug_rerun', ['truncated_generation_parsed_as_action'])


def test_missing_result_and_cancelled_result_are_continuations(tmp_path):
    assert classify_trial(None)[0] == 'continuation'
    (tmp_path / 'result.json').write_text(json.dumps(dict(
        finished_at='2026-09-09', exception_info={'exception_type': 'CancelledError'})))
    assert classify_trial(tmp_path)[0] == 'continuation'


@pytest.mark.parametrize('reward', [0, 1])
def test_incomplete_turn_bug_is_selected_even_when_task_succeeded(tmp_path, reward):
    (tmp_path / 'result.json').write_text(json.dumps(dict(
        finished_at='2026-09-09', verifier_result={'rewards': {'reward': reward}})))
    (tmp_path / 'agent').mkdir()
    event = dict(event='generation_incomplete', status='incomplete_reasoning', sample_id=1)
    (tmp_path / 'agent/cumulative_mcmc_events.jsonl').write_text(json.dumps(event) + '\n')
    assert classify_trial(tmp_path)[:2] == ('bug_rerun', ['incomplete_generation_recorded_as_turn'])


def test_correctly_discarded_generation_is_not_the_old_turn_bug(tmp_path):
    (tmp_path / 'result.json').write_text(json.dumps({'finished_at': '2026-09-09'}))
    (tmp_path / 'agent').mkdir()
    event = dict(event='generation_incomplete', status='length', sample_id=1, discarded=True)
    (tmp_path / 'agent/cumulative_mcmc_events.jsonl').write_text(json.dumps(event) + '\n')
    assert classify_trial(tmp_path)[:2] == ('retained', [])


def test_resume_manifest_keeps_previous_retained_tasks_and_never_uses_reward_to_select(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    config = {'job_name': 'old', 'jobs_dir': str(tmp_path), 'datasets': [{'task_names': ['pending']}],
              'environment': {'kwargs': {}}, 'agents': [{'kwargs': {'temperature': 0.5}}]}
    (source / 'config.json').write_text(json.dumps(config))
    previous = tmp_path / 'previous.json'
    previous.write_text(json.dumps({'tasks': [dict(task='retained-fail', cohort='retained',
                                                   source_reward=0, source_trial='previous-trial')]}))
    out = tmp_path / 'new.json'
    manifest = prepare(source, out, tmp_path / 'manifest.json', job_name='new',
                       previous_manifest=previous, allow_eol_bullseye=True)
    assert manifest['counts'] == {'continuation': 1, 'retained': 1}
    new = json.loads(out.read_text())
    assert new['datasets'][0]['task_names'] == ['pending']
    assert new['agents'] == config['agents']
    assert new['environment']['kwargs']['allow_eol_bullseye']
    assert new['environment']['kwargs']['score_before_artifact_collection']
    assert new['artifacts'] == []


@pytest.mark.parametrize('reward', [0, 1])
def test_preserve_completed_keeps_score_even_if_cleanup_was_cancelled(tmp_path, reward):
    (tmp_path / 'result.json').write_text(json.dumps(dict(
        verifier_result={'rewards': {'reward': reward}},
        exception_info={'exception_type': 'CancelledError'})))
    assert classify_trial(tmp_path, preserve_completed=True, rerun=True)[:2] == ('retained', [])


@pytest.mark.parametrize('exception', ['IncompleteGenerationError', 'AddTestsDirError'])
def test_preserve_completed_only_reruns_explicit_unscored_errors(tmp_path, exception):
    (tmp_path / 'result.json').write_text(json.dumps(dict(
        finished_at='2026-09-09', exception_info={'exception_type': exception})))
    assert classify_trial(tmp_path, preserve_completed=True)[:2] == ('retained', [])
    assert classify_trial(tmp_path, preserve_completed=True, rerun=True)[:2] == (
        'bug_rerun', ['explicit_unscored_bug_rerun'])


def test_preserve_completed_resumes_unscored_cancelled_and_missing_trials(tmp_path):
    assert classify_trial(None, preserve_completed=True)[0] == 'continuation'
    (tmp_path / 'result.json').write_text(json.dumps(dict(
        finished_at='2026-09-09', exception_info={'exception_type': 'CancelledError'})))
    assert classify_trial(tmp_path, preserve_completed=True)[0] == 'continuation'


def test_preserve_completed_cohort_keeps_feal_and_reruns_caffe(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    config = {'job_name': 'old', 'jobs_dir': str(tmp_path),
              'datasets': [{'task_names': ['caffe', 'feal', 'pending']}],
              'environment': {'kwargs': {}}}
    (source / 'config.json').write_text(json.dumps(config))
    for task, exception in [('caffe', 'AddTestsDirError'), ('feal', 'IncompleteGenerationError')]:
        trial = source / f'{task}__trial'
        trial.mkdir()
        (trial / 'config.json').write_text('{}')
        (trial / 'result.json').write_text(json.dumps(dict(
            finished_at='2026-09-09', exception_info={'exception_type': exception})))
    out = tmp_path / 'new.json'
    manifest = prepare(source, out, tmp_path / 'manifest.json',
                       preserve_completed=True, rerun_tasks=['caffe'])
    assert manifest['counts'] == {'bug_rerun': 1, 'retained': 1, 'continuation': 1}
    assert manifest['explicit_rerun_tasks'] == ['caffe']
    assert json.loads(out.read_text())['datasets'][0]['task_names'] == ['caffe', 'pending']
    feal = next(row for row in manifest['tasks'] if row['task'] == 'feal')
    assert feal['source_exception'] == 'IncompleteGenerationError'
    with pytest.raises(ValueError, match='Unknown rerun tasks'):
        prepare(source, out, tmp_path / 'manifest.json',
                preserve_completed=True, rerun_tasks=['typo'])
