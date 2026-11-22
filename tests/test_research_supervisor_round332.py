"""Outages must retain completed scores and make incomplete jobs resumable."""
import json
import time
from unittest.mock import patch
from scripts import supervise_research_round332 as supervisor
from scripts import skillsbench_official_gateway_round310 as gateway


def test_reopen_retains_valid_zero_and_partial_outputs(tmp_path):
    jobs=[dict(id='done-zero'),dict(id='partial'),dict(id='failed')]
    for job,phase in zip(jobs,['finished','needs_attention','failed']):
        folder=tmp_path/'jobs'/job['id'];folder.mkdir(parents=True)
        (folder/'terminal.json').write_text(json.dumps(dict(phase=phase,score=0)))
        (folder/'metadata.json').write_text('preserved valid result')
    with patch.object(supervisor,'D',tmp_path):
        reopened=supervisor.reopen_incomplete(dict(jobs=jobs))
    assert reopened==['partial','failed']
    assert (tmp_path/'jobs/done-zero/terminal.json').exists()
    for name in ['partial','failed']:
        folder=tmp_path/'jobs'/name
        assert not (folder/'terminal.json').exists()
        assert (folder/'metadata.json').read_text()=='preserved valid result'
        assert len(list((folder/'recovery_round332').glob('terminal_*.json')))==1


def test_gateway_excludes_unverified_primary_and_admits_ready_remote(tmp_path):
    remote=tmp_path/'backend_readiness_remote.json'
    remote.write_text(json.dumps(dict(phase='ready',checked_at_epoch=time.time(),backend='http://remote:18600')))
    with patch.dict('os.environ',dict(SKILLSBENCH_REQUIRE_READY_PRIMARY='1',SKILLSBENCH_READINESS_FILES=str(remote)),clear=True),patch.object(gateway,'DEST',tmp_path):
        assert gateway.ready_backends()==['http://remote:18600']


def test_supervisor_waits_for_fresh_readiness(tmp_path):
    skills=tmp_path/'skills';skills.mkdir()
    (skills/'backend_readiness_stale.json').write_text(json.dumps(dict(phase='ready',checked_at_epoch=time.time()-200,backend='http://stale')))
    (tmp_path/'backend_readiness_local_round332.json').write_text(json.dumps(dict(phase='waiting_for_model',checked_at_epoch=time.time())))
    with patch.object(supervisor,'D',tmp_path),patch.object(supervisor.campaign,'SKILLS',skills):
        assert supervisor.ready_states()==[]
