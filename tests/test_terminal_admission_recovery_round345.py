import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from scripts import run_terminal_research_round335 as runner


def setup_job(tmp_path):
    source=tmp_path/'source';source.mkdir()
    (source/'templates.json').write_text(json.dumps({'task':{}}))
    folder=tmp_path/'job';folder.mkdir()
    job=dict(id='probe',tasks=['task'],policy='method_explore_first',seed=111,
             source_snapshot=str(source),attempt_limit=6)
    return folder,job


def test_bad_registry_stops_before_any_trial_is_spawned(tmp_path):
    folder,job=setup_job(tmp_path)
    with patch('scripts.shared_endpoint_actor_reservations.snapshot',
               side_effect=json.JSONDecodeError('corrupt registry','',0)), \
         patch.object(runner.subprocess,'Popen') as spawn:
        with pytest.raises(json.JSONDecodeError):runner.run_job(folder,job,{}, {})
    spawn.assert_not_called()


def test_retry_allowance_preserves_pre_admission_history_and_first_valid_zero(tmp_path):
    folder,job=setup_job(tmp_path)
    rows=[dict(name=f'old{i}',task='task',outcome=str(folder/f'missing{i}.json'),attempt=i)
          for i in range(1,4)]
    (folder/'terminal_manifest.json').write_text(json.dumps(dict(rows=rows,job=job)))
    def spawn(command,**kwargs):
        manifest=json.loads((folder/'terminal_manifest.json').read_text())
        row=manifest['rows'][-1];assert row['attempt']==4
        p=Path(row['outcome']);p.parent.mkdir(parents=True)
        p.write_text(json.dumps(dict(phase='terminal',raw_reward=0,actual_resources_verified=True,
            cleanup_complete=True,original_official_verifier=True,verifier_stdout_present=True,
            original_exception=None,physical_RPC={})))
        return SimpleNamespace(pid=99999999,returncode=0,poll=lambda:0)
    with patch('scripts.shared_endpoint_actor_reservations.snapshot',return_value={}), \
         patch.object(runner,'ready_states',return_value=['http://local:18610']), \
         patch.object(runner,'build_config',return_value={}),patch.object(runner.subprocess,'Popen',side_effect=spawn), \
         patch.object(runner.time,'sleep'),patch.object(runner.campaign,'D',tmp_path):
        result=runner.run_job(folder,job,{}, {})
    assert result['phase']=='finished'
    recorded=json.loads((folder/'terminal_manifest.json').read_text())['rows']
    assert len(recorded)==4 and recorded[:3]==rows
    scores=json.loads((folder/'terminal_scores.json').read_text())
    assert scores['valid']==1 and scores['scores']['task']==0
