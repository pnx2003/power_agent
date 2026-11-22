import json

from harbor.metrics.mean import Mean
from harbor.models.job.config import RetryConfig

from scripts.run_terminal_research_round335 import first_valid,valid_outcome


def outcome(folder,stdout,reward=None,error='VerifierTimeoutError',resources=True):
    folder.mkdir(parents=True)
    verifier=folder/'verifier';verifier.mkdir()
    (verifier/'test-stdout.txt').write_text(stdout)
    path=folder/'outcome.json'
    path.write_text(json.dumps(dict(phase='terminal',raw_reward=reward,actual_resources_verified=resources,
        cleanup_complete=True,original_official_verifier=True,verifier_stdout_present=True,
        original_exception=dict(exception_type=error) if error else None)))
    return path


def test_official_harbor_does_not_retry_verifier_timeouts_and_scores_missing_rewards_as_zero():
    assert 'VerifierTimeoutError' in RetryConfig().exclude_exceptions
    assert Mean().compute([None,{'reward':1}])['mean']==.5


def test_executed_timeout_is_kept_before_later_success_and_raw_evidence_is_unchanged(tmp_path):
    first=outcome(tmp_path/'first','=== test session starts ===\ncollected 1 item\n')
    later=outcome(tmp_path/'later','passed',reward=1,error=None)
    before=first.read_text()
    view=valid_outcome(first)
    assert view['raw_reward']==0 and view['scoring_recorded_raw_reward'] is None
    assert first.read_text()==before and json.loads(first.read_text())['raw_reward'] is None
    selected=first_valid(dict(rows=[dict(task='task',outcome=str(first)),dict(task='task',outcome=str(later))]))
    assert selected['task']['outcome']==str(first)
    assert selected['task']['outcome_data']['raw_reward']==0


def test_dependency_timeout_and_unverified_resources_remain_unknown(tmp_path):
    setup=outcome(tmp_path/'setup','Downloading uv...\nWaiting for package mirror...')
    wrong_resources=outcome(tmp_path/'wrong','test session starts\ncollected 1 item\n',resources=False)
    assert valid_outcome(setup) is None
    assert valid_outcome(wrong_resources) is None
