"""Paired official-deadline development pilot; one additional trial per host.

Keep v83 workers and SkillsBench queue unchanged. Freeze each new actor source.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from datetime import datetime,timezone
from pathlib import Path

from harbor.models.job.config import JobConfig
from scripts.run_tb21_v79_sampling import ROOT, RUNNER, alive
from scripts.analyze_v68_results import result_metadata

MANIFEST=ROOT/'artifacts/research_value_mh_v1_launch_20261011.json'
SOURCE=ROOT/'artifacts/research_value_mh_v1_source_20261011'
TASKS={145:['query-optimize','financial-document-processor'],
       152:['filter-js-from-html','nginx-request-logging']}
ARMS=['value_mh','guide','memory_mh','identity_mh']


def save(m):
    p=MANIFEST.with_suffix('.tmp');p.write_text(json.dumps(m,indent=2)+'\n');p.replace(MANIFEST)


def prepare():
    if MANIFEST.exists():return json.loads(MANIFEST.read_text())
    for directory in ('power_agent','scripts'):
        shutil.copytree(ROOT/directory,SOURCE/directory,
            ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    memory=SOURCE/'compiled_training_experience.json'
    shutil.copyfile(ROOT/'artifacts/v83_long_reply_source_20261011/compiled_training_experience.json',memory)
    cells=[]
    for host,tasks in TASKS.items():
        previous=json.loads((ROOT/'artifacts'/f'tb21-v83-memory-mh-long80000-remote{host}-shard0-20261011.json').read_text())
        for task in tasks:
            spec=tomllib.loads((Path(previous['datasets'][0]['path'])/task/'task.toml').read_text())
            official=spec['agent']['timeout_sec'];seed=2026101100+host
            for arm in ARMS:
                cfg=json.loads(json.dumps(previous));name=f'research-v1-{arm}-{task}-remote{host}-20261011'
                cfg['job_name']=name;cfg['datasets'][0]['task_names']=[task];cfg['n_concurrent_trials']=1
                # Preserve official verifier, environment and agent limits.
                actor=cfg['agents'][0];actor.update(name=arm,concurrency_group=name,override_timeout_sec=None)
                k=actor['kwargs'];k.update(sampling_seed=seed,total_token_limit=131072,
                    sampling_budget_sec=official,sampling_boundary_reserve_sec=min(90,.1*official),
                    experience_index_path=str(memory),sampling_mode='guide' if arm=='guide' else 'memory_mh',
                    block_size=4096,mh_rewind_tokens=2048)
                k['llm_kwargs']['max_tokens']=80000
                if arm in ('value_mh','identity_mh'):
                    actor['import_path']='power_agent.value_guided_experience_mh:ValueGuidedExperienceMH'
                    k.update(public_value_lambda=4.,public_value_enabled=arm=='value_mh')
                else:
                    actor['import_path']='power_agent.practical_experience_mh:PracticalExperienceMH'
                JobConfig.model_validate(cfg)
                path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
                cells.append(dict(host=host,task=task,arm=arm,seed=seed,agent_timeout_sec=official,
                    config=str(path),job=str(ROOT/'jobs'/name),log=str(ROOT/'logs'/f'{name}.log'),
                    pid=None,status='prepared'))
    m=dict(created_at=datetime.now(timezone.utc).isoformat(),source_snapshot=str(SOURCE),cells=cells,
        arms=ARMS,total_trials=len(cells),development_tasks=TASKS,additional_concurrency_per_host=1,
        actor_cap=80000,total_returned_cap=131072,public_value_lambda=4.,
        experimental_claim='Proxy-value target and kernel audit; no global exact sample or true-reward RL equivalence.',
        selection='Development set contains historical failure, discordant and passing tasks; not a held-out final result.',
        existing_v83_runs_unchanged=True,status='prepared',scheduler_pid=None)
    save(m);return m


def collect(m):
    for c in m['cells']:
        results=list(Path(c['job']).glob('*/result.json'))
        if results:
            rows=[result_metadata(p) for p in results];latest=max(rows,key=lambda r:r['finished_at'] or '')
            c.update(result=latest,status='finished' if latest['exception'] is None else 'trial_error')
        elif c.get('pid') and not alive(c['pid']):c['status']='stopped_without_result'
    return m


def schedule():
    m=prepare();m.update(scheduler_pid=os.getpid(),status='running',additional_concurrency_per_host=2);save(m)
    while True:
        collect(m)
        for host in TASKS:
            occupied=sum(c['host']==host and alive(c.get('pid')) for c in m['cells'])
            while occupied<m['additional_concurrency_per_host']:
                pending=next((c for c in m['cells'] if c['host']==host and c['status']=='prepared'),None)
                if pending is None:break
                with Path(pending['log']).open('ab') as out:
                    p=subprocess.Popen(['bash',str(RUNNER),'--config-plan',pending['config'],'--run'],
                        cwd=ROOT,env=dict(os.environ,V78_SOURCE_SNAPSHOT=str(SOURCE)),stdin=subprocess.DEVNULL,
                        stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
                pending.update(pid=p.pid,status='running',launched_at=datetime.now(timezone.utc).isoformat())
                occupied+=1
                print(json.dumps(dict(event='launched',host=host,task=pending['task'],arm=pending['arm'],pid=p.pid)),flush=True)
                save(m)
        save(m)
        if all(c['status'] in ('finished','trial_error','stopped_without_result') for c in m['cells']):
            m['status']='finished';save(m);break
        time.sleep(15)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--schedule',action='store_true');a=p.parse_args()
    if a.schedule:schedule()
    else:
        m=prepare();print(json.dumps(dict(manifest=str(MANIFEST),trials=m['total_trials'],arms=ARMS)))
