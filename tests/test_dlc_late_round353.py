import json
from pathlib import Path
from unittest.mock import patch

from scripts import export_dlc_late_round353 as export
from scripts import dlc_late_evaluate_round353 as dlc


def test_late_export_keeps_priority_on_current_machines_and_owns_every_job_once(tmp_path):
    root=Path('/cpfs01/pnx/power_agent/artifacts/research_supplement_round326_20261021')
    path=root/'plan_before_round353.json'
    before=json.loads((path if path.exists() else root/'plan.json').read_text())
    for job in before['jobs'][:4]:
        folder=tmp_path/'jobs'/job['id'];folder.mkdir(parents=True)
        (folder/'terminal.json').write_text(json.dumps(dict(phase='finished',completed_units=len(job['tasks']))))
    result,packs=export.partition(before,tmp_path)
    local={j['id'] for j in result['jobs']};external={j['id'] for j in result['external_jobs']}
    assert len(local)==22 and len(external)==69 and not local&external
    assert local|external=={j['id'] for j in before['jobs']}
    priority=set(before['terminal_priority_round345']['priority'])|set(before['cross_benchmark_priority_round351']['promoted_jobs'])
    assert priority<=local
    listed=[j['id'] for pack in packs for j in pack['jobs']]
    assert len(listed)==len(set(listed))==69 and set(listed)==external
    assert len(packs)==8 and all(p['seed']==111 for p in packs)
    assert all(p['model_base']=='http://127.0.0.1:18600' for p in packs)
    assert all(j==next(x for x in before['jobs'] if x['id']==j['id']) for pack in packs for j in pack['jobs'])


def test_remaining_count_preserves_valid_zero_and_excludes_unknown(tmp_path):
    job=dict(id='job',benchmark='terminalbench',tasks=['a','b','c'])
    folder=tmp_path/'jobs/job';folder.mkdir(parents=True)
    (folder/'terminal_scores.json').write_text(json.dumps(dict(scores={'a':0,'b':None,'c':1})))
    assert export.completed_units(tmp_path,job)==2


def test_gateway_is_pinned_to_dlc_model_instead_of_existing_remote_readiness(tmp_path):
    env=dlc.local_environment(tmp_path/'job',tmp_path/'run','http://127.0.0.1:18600')
    assert env['SKILLSBENCH_BACKEND_ALLOWLIST']=='http://127.0.0.1:18600'
    assert env['SKILLSBENCH_REQUIRE_READY_PRIMARY']=='1'
    assert env['SKILLSBENCH_READINESS_FILES']==str(tmp_path/'run/backend_readiness_dlc353.json')
    assert env['RESEARCH_VM_WORKERS']=='8'
    assert all(k not in env for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'])


def test_skills_does_not_adopt_other_nodes_workers_and_retains_valid_zero(tmp_path):
    original=tmp_path/'original';original.mkdir();folder=original/'jobs/skills';folder.mkdir(parents=True)
    template=dict(task='a',task_path='/tasks/a',cpus=2,memory_mb=4096,agent_timeout_sec=900,verifier_timeout_sec=300)
    (original/'skills_template.json').write_text(json.dumps([template,dict(template,task='b')]))
    rows=[dict(template,arm='thought05',valid=True,reward=0,phase='terminal',attempts=[]),
        dict(template,task='b',arm='thought05',valid=False,reward=None,phase='running',worker='thought05-0',attempts=[])]
    (folder/'manifest.json').write_text(json.dumps(dict(rows=rows)))
    (folder/'retry_controller_round315.json').write_text(json.dumps(dict(workers={'thought05-0':{'session_id':'foreign-node-vm'}})))
    private=folder/'private';private.mkdir();(private/'thought05-0.json').write_text(json.dumps(dict(session_id='foreign-node-vm')))
    seed=tmp_path/'seed/private';seed.mkdir(parents=True);(seed/'network_proxy_round315.json').write_text('{}')
    with patch.object(dlc.campaign,'SKILLS',seed.parent):
        dlc.prepare_skills(folder,dict(tasks=['a','b']),original,tmp_path/'run',tmp_path/'empty_previous')
    saved=json.loads((folder/'manifest.json').read_text())['rows']
    assert saved[0]['valid'] and saved[0]['reward']==0
    assert saved[1]['phase']=='queued' and saved[1]['reward'] is None
    assert json.loads((folder/'retry_controller_round315.json').read_text())['workers']=={}
    assert not (private/'thought05-0.json').exists()
    assert (private/'before_dlc353/thought05-0.json').exists()


def test_readiness_records_only_the_pack_endpoint(tmp_path):
    dlc.write_readiness(tmp_path,'http://127.0.0.1:18600')
    row=json.loads((tmp_path/'backend_readiness_dlc353.json').read_text())
    assert row['phase']=='ready' and row['backend']=='http://127.0.0.1:18600'


def test_official_helper_progress_is_separate_from_pack_coordinator(tmp_path):
    original=tmp_path/'original';original.mkdir()
    run=tmp_path/'run';control=run/'job_controls/job'
    with patch.object(dlc.campaign,'D',original),patch.object(dlc.campaign,'PORT',0),patch.object(dlc.campaign,'PYTHON',Path('/unused')):
        dlc.configure(dict(campaign_root=str(original)),control,18753)
        assert dlc.campaign.D==control
        assert dlc.campaign.D/'progress.json'!=run/'progress.json'


def test_asset_proxy_serves_cached_bytes_without_legacy_proxy_process(tmp_path):
    import http.server
    import threading
    import httpx
    from scripts import dlc_download_proxy_round353 as proxy
    source=tmp_path/'runtime.tar.gz';source.write_bytes(b'cached-original-runtime')
    with patch.dict(proxy.FILES,{'runtime.tar.gz':source},clear=True):
        server=http.server.ThreadingHTTPServer(('127.0.0.1',0),proxy.DLCProxy)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            with httpx.Client(proxy=f'http://127.0.0.1:{server.server_port}',trust_env=False) as client:
                response=client.get('http://skillsbench-runtime.local/runtime.tar.gz')
            assert response.status_code==200 and response.content==source.read_bytes()
        finally:server.shutdown();server.server_close()


def test_interruption_cleans_only_ungraded_trial_and_preserves_official_zero(tmp_path):
    import sys
    from types import SimpleNamespace
    folder=tmp_path/'job';folder.mkdir()
    rows=[]
    for task,pid,graded in [('zero',101,True),('interrupted',202,False)]:
        trial=folder/task;trial.mkdir();path=trial/'outcome.json'
        outcome=dict(phase='terminal',raw_reward=0,actual_resources_verified=True,cleanup_complete=True,
            original_official_verifier=True,verifier_stdout_present=True,original_exception=None) if graded else dict(phase='admitted')
        path.write_text(json.dumps(outcome));(trial/'trial.log').write_text('[agentbay] session=vm-'+task)
        rows.append(dict(task=task,pid=pid,outcome=str(path)))
    (folder/'terminal_manifest.json').write_text(json.dumps(dict(rows=rows)))
    deleted=[]
    client=SimpleNamespace(get=lambda sid:SimpleNamespace(success=True,session=sid),
        delete=lambda sid:(deleted.append(sid) or SimpleNamespace(success=True)))
    with patch.dict(sys.modules,{'agentbay':SimpleNamespace(AgentBay=lambda:client)}), \
         patch('dotenv.load_dotenv'),patch('scripts.shared_endpoint_actor_reservations.process_live',return_value=True), \
         patch.object(dlc.os,'kill') as kill:
        dlc.cleanup_terminal(folder)
    assert [call.args[0] for call in kill.call_args_list]==[202]
    assert deleted==['vm-interrupted']
    assert json.loads((folder/'zero/outcome.json').read_text())['raw_reward']==0
