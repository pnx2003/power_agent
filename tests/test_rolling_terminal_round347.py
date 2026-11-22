import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from scripts import run_terminal_research_round335 as runner


def test_two_dispatchers_run_one_batch_once_and_keep_a_valid_zero(tmp_path):
    calls=[]
    def body(folder,job,env,status):
        calls.append(threading.get_ident());time.sleep(.05)
        runner.campaign.write(folder/'terminal_scores.json',dict(valid=1,passed=0,planned=1,scores={'task':0}))
        return dict(phase='finished',pending=[],completed_units=1)
    folder=tmp_path/'batch'
    with patch.object(runner,'_run_job_body',side_effect=body):
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(runner.run_job,folder,{}, {},{}) for _ in range(2)]
            results=[f.result() for f in futures]
    assert len(calls)==1
    assert all(r['phase']=='finished' for r in results)
    assert json.loads((folder/'terminal_scores.json').read_text())['scores']['task']==0
    assert json.loads((folder/'terminal.json').read_text())['completed_units']==1
