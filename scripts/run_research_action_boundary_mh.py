"""Queue balanced development arms in two shared research slots alongside v1.

Old TB refill and SkillsBench workers are left running. Each host waits for its
v1 trials release research slots one by one. The descriptive public-prefix
diagnostic is independently queued and does not reserve a benchmark slot.
"""
import argparse
import json
import os
import shutil
import subprocess
import time
from datetime import datetime,timezone
from pathlib import Path

from harbor.models.job.config import JobConfig

from scripts.run_tb21_v79_sampling import ROOT,RUNNER,alive
from scripts.analyze_v68_results import result_metadata
from scripts.run_research_value_mh import MANIFEST as FIRST_MANIFEST,collect as collect_first

MANIFEST=ROOT/'artifacts/research_action_boundary_v2_launch_20261011.json'
SOURCE=ROOT/'artifacts/research_action_boundary_v2_source_20261011'
ARMS=['boundary_value','boundary_neutral','guide']


def save(m):
    p=MANIFEST.with_suffix('.tmp');p.write_text(json.dumps(m,indent=2)+'\n');p.replace(MANIFEST)


def prepare():
    if MANIFEST.exists():return json.loads(MANIFEST.read_text())
    preflight=json.loads((ROOT/'artifacts/action_boundary_native_preflight_20261011.json').read_text())
    assert preflight['passed']
    for directory in ('power_agent','scripts'):
        shutil.copytree(ROOT/directory,SOURCE/directory,
            ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    memory=SOURCE/'compiled_training_experience.json'
    shutil.copyfile(ROOT/'artifacts/v83_long_reply_source_20261011/compiled_training_experience.json',memory)
    first=json.loads(FIRST_MANIFEST.read_text());cells=[]
    for host,tasks in first['development_tasks'].items():
        host=int(host)
        for index,task in enumerate(tasks):
            template=next(c for c in first['cells'] if c['host']==host and c['task']==task and c['arm']=='guide')
            # Rotate arm order across tasks/hosts; a fixed small development
            # design cannot remove resource-contention or seed uncertainty.
            rotation=(index+(host==152))%len(ARMS)
            order=ARMS[rotation:]+ARMS[:rotation]
            for arm in order:
                cfg=json.loads(Path(template['config']).read_text())
                name=f'research-v2-{arm}-{task}-remote{host}-20261011'
                cfg['job_name']=name;cfg['n_concurrent_trials']=1
                actor=cfg['agents'][0];actor.update(name=arm,concurrency_group=name,n_concurrent=1)
                k=actor['kwargs'];k.update(experience_index_path=str(memory),sampling_mode='guide',
                    proposal_token_multiplier=None,proposal_token_limit=32768)
                if arm!='guide':
                    actor['import_path']='power_agent.action_boundary_value_mh:ActionBoundaryValueMH'
                    k.update(public_value_lambda=2. if arm=='boundary_value' else 0.,
                        action_proposal_tokens=8192,action_proposal_timeout_sec=60.,
                        action_score_timeout_sec=15.)
                JobConfig.model_validate(cfg)
                path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
                cells.append(dict(host=host,task=task,arm=arm,seed=template['seed'],
                    agent_timeout_sec=template['agent_timeout_sec'],config=str(path),
                    job=str(ROOT/'jobs'/name),log=str(ROOT/'logs'/f'{name}.log'),
                    pid=None,status='prepared'))
    m=dict(created_at=datetime.now(timezone.utc).isoformat(),source_snapshot=str(SOURCE),
        cells=cells,arms=ARMS,total_trials=len(cells),scheduler_pid=None,status='prepared',
        development_tasks=first['development_tasks'],additional_concurrency_per_host=1,
        actor_reply_cap=80000,optional_reply_cap=8192,total_returned_cap=131072,
        optional_total_cap=32768,public_value_lambda=2.,official_agent_timeouts=True,
        online_hidden_reward_used=False,public_evaluation_used_for_fitting=False,
        rationale='Short valid responses share raw T1 probability under both caps. '
          'Long/poll/invalid responses are protected on both sides. Neutral arm '
          'generates and scores candidates identically with lambda zero.',
        interpretation='Four development tasks, one seed; no held-out gain claim. '
          'Ideal conditional kernel audit does not prove global trajectory exactness.',
        dependencies=[str(FIRST_MANIFEST),str(ROOT/'artifacts/public_value_rank_queue_20261011.json')])
    save(m);return m


def host_ready(host):
    first=collect_first(json.loads(FIRST_MANIFEST.read_text()))
    current=collect(json.loads(MANIFEST.read_text()))
    return sum(c['host']==host and alive(c.get('pid'))
        for c in first['cells']+current['cells'])<2


def collect(m):
    for c in m['cells']:
        results=list(Path(c['job']).glob('*/result.json'))
        if results:
            rows=[result_metadata(p) for p in results]
            latest=max(rows,key=lambda r:r['finished_at'] or '')
            c.update(result=latest,status='finished' if latest['exception'] is None else 'trial_error')
        elif c.get('pid') and not alive(c['pid']):c['status']='stopped_without_result'
    return m


def schedule():
    m=prepare();m.update(scheduler_pid=os.getpid(),status='waiting_or_running',additional_concurrency_per_host=2);save(m)
    while True:
        collect(m)
        first=collect_first(json.loads(FIRST_MANIFEST.read_text()))
        for host in (145,152):
            occupied=sum(c['host']==host and alive(c.get('pid')) for c in m['cells']+first['cells'])
            while occupied<m['additional_concurrency_per_host']:
                c=next((c for c in m['cells'] if c['host']==host and c['status']=='prepared'),None)
                if c is None:break
                with Path(c['log']).open('ab') as stream:
                    p=subprocess.Popen(['bash',str(RUNNER),'--config-plan',c['config'],'--run'],
                        cwd=ROOT,env=dict(os.environ,V78_SOURCE_SNAPSHOT=c.get('source_snapshot',str(SOURCE))),
                        stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                c.update(pid=p.pid,status='running',launched_at=datetime.now(timezone.utc).isoformat());occupied+=1
                save(m);print(json.dumps(dict(event='launched',host=host,task=c['task'],arm=c['arm'],pid=p.pid)),flush=True)
        save(m)
        if all(c['status'] in ('finished','trial_error','stopped_without_result') for c in m['cells']):
            m['status']='finished';save(m);return
        time.sleep(20)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--schedule',action='store_true');args=p.parse_args()
    if args.schedule:schedule()
    else:
        m=prepare();print(json.dumps(dict(manifest=str(MANIFEST),trials=m['total_trials'],arms=m['arms'])))
