import json
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import run_terminal_research_round335 as runner


@pytest.mark.parametrize('legacy_failure',[False,True])
def test_eagain_does_not_consume_an_attempt_or_replace_a_valid_zero(tmp_path,legacy_failure):
    source=tmp_path/'source';source.mkdir()
    template=dict(agent=dict(kwargs={}),environment=dict(kwargs={}))
    (source/'templates.json').write_text(json.dumps({'done':template,'new':template}))
    folder=tmp_path/'batch';folder.mkdir()
    retained=dict(name='done',task='done',outcome='retained-zero')
    rows=[retained]
    if legacy_failure:rows.append(dict(name='old-unstarted',task='new',outcome=str(folder/'missing.json')))
    (folder/'terminal_manifest.json').write_text(json.dumps(dict(rows=rows)))
    (folder/'terminal_scores.json').write_text('{"scores":{"done":0}}')
    job=dict(policy='fixed_explore',seed=111,source_snapshot=str(source),tasks=['done','new'])
    if legacy_failure:job.update(attempt_limit=1,unstarted_attempt_offsets={'new':1})
    class StopAfterFirstWait(Exception):pass
    def wait(seconds):
        assert json.loads((folder/'terminal_manifest.json').read_text())['rows']==rows
        assert json.loads((folder/'terminal_scores.json').read_text())['scores']=={'done':0}
        assert json.loads((folder/'admission_retry.json').read_text())['attempt_consumed'] is False
        raise StopAfterFirstWait
    with patch.object(runner,'summarize',return_value={'done':dict(outcome_data=dict(raw_reward=0))}), \
            patch('power_agent.experiment_priority_round376.defer',return_value=False), \
            patch.object(runner,'ready_states',return_value=['http://model']), \
            patch('scripts.shared_endpoint_actor_reservations.snapshot',return_value={}), \
            patch.object(runner.subprocess,'Popen',side_effect=BlockingIOError(11,'Resource temporarily unavailable')), \
            patch.object(runner.time,'sleep',wait),pytest.raises(StopAfterFirstWait):
        runner._run_job_body(folder,job,{}, {})
