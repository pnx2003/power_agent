"""One native-proven package preparation repair for the original offline task."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import signal
import time
from harbor.models.job.config import JobConfig
from harbor.models.task.task import Task
from scripts.run_v83_skillsbench import ROOT,MANIFEST,SOURCE,save
from scripts.run_tb21_v79_sampling import alive

OUTPUT=ROOT/'artifacts/skills_offline_package_refill_20261011.json'
IMPORT='power_agent.skillsbench_prepared_network_environment:SkillsBenchPreparedNetworkArchiveEnvironment'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true');args=parser.parse_args()
    manifest=json.loads(MANIFEST.read_text());cell=next(c for c in manifest['cells'] if c['task']=='bike-rebalance')
    if cell.get('offline_package_setup_refill'):
        print(json.dumps(dict(status='already_recorded',record=str(OUTPUT))));return
    assert cell['status']=='finished' and not alive(cell.get('pid'))
    result_path=next(Path(cell['job']).glob('*/result.json'));result=json.loads(result_path.read_text())
    assert result.get('agent_execution') is None and result.get('verifier_result') is None and not result.get('agent_result')
    error=result['exception_info'];assert error['exception_type']=='AgentBayImagePreflightError' and 'Temporary failure resolving' in error['exception_message']
    task=Task(ROOT/'artifacts/v83_skillsbench_tasks_20261011'/cell['task']);assert task.config.environment.network_mode.value=='no-network'
    if not args.apply:
        print(json.dumps(dict(mode='review',task=cell['task'],host=cell['host'],reason='original no-network container could not fetch provider setup packages',previous_job=cell['job'],actor_started=False)));return
    native=json.loads((ROOT/'artifacts/skills_offline_package_native_20261011.json').read_text());assert native['native_passed'] and native['original_network_restored'] and native['outside_connection_blocked'] and native['task']==cell['task']
    scheduler=manifest.get('scheduler_pid')
    if alive(scheduler,b'scripts.run_v83_skillsbench'):
        os.kill(scheduler,signal.SIGTERM)
        while alive(scheduler,b'scripts.run_v83_skillsbench'):time.sleep(.1)
    manifest=json.loads(MANIFEST.read_text());cell=next(c for c in manifest['cells'] if c['task']=='bike-rebalance')
    assert cell['status']=='finished' and not alive(cell.get('pid'))
    original_config=Path(cell['config']);cfg=json.loads(original_config.read_text())
    previous={k:cell[k] for k in ['job','config','log','pid']}
    previous.update(result_path=str(result_path),result=result,reason='pre_agent_offline_network_blocked_provider_package_setup',attempt_kind='offline_package_setup_failure')
    cell.setdefault('previous_infrastructure_attempts',[]).append(previous)
    name=cfg['job_name']+'-offline-package-refill1';cfg['job_name']=name;cfg['agents'][0]['concurrency_group']=name;cfg['environment']['import_path']=IMPORT
    JobConfig.model_validate(cfg)
    config=ROOT/'artifacts'/f'{name}.json';config.write_text(json.dumps(cfg,indent=2)+'\n')
    shutil.copyfile(ROOT/'power_agent/skillsbench_prepared_network_environment.py',SOURCE/'power_agent/skillsbench_prepared_network_environment.py')
    cell.update(job=str(ROOT/'jobs'/name),config=str(config),log=str(ROOT/'logs'/f'{name}.log'),pid=None,status='prepared',offline_package_setup_refill=1,preparation_network_repair='temporary package-only bridge; original no-network restored before actor')
    manifest['cells']=[cell]+[c for c in manifest['cells'] if c['task']!=cell['task']];save(manifest)
    out=dict(at=datetime.now(timezone.utc).isoformat(),task=cell['task'],host=cell['host'],config=str(config),previous_config=str(original_config),previous_result_path=str(result_path),native_proof=str(ROOT/'artifacts/skills_offline_package_native_20261011.json'),original_network_policy='no-network',original_actor_caps_and_official_timeouts_changed=False,original_task_count=len(manifest['cells']),new_base_tasks=0,live_jobs_stopped=False,one_network_repair_refill=True)
    OUTPUT.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)

if __name__=='__main__':main()
