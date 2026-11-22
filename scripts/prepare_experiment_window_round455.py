"""Register a fresh resource window while preserving live trials and valid scores."""
import copy
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT))
from scripts.queue_skills_tuning_round416 import read,write,environment
from scripts.shared_endpoint_actor_reservations import process_live,CAP_CONFIG
from scripts.queue_experiments_round455 import RUN,PY,KEYS


def prepare():
    if (RUN/'registration.json').exists():return read(RUN/'registration.json')
    RUN.mkdir(parents=True,exist_ok=True);now=time.time();jobs=[]
    q35=['http://127.0.0.1:18600']+['http://109.22.128.'+s+':18600' for s in ['147','168','169','153','155','140','154']]
    q36=['http://109.22.128.164:8000','http://109.22.128.141:8000']
    caps={e.removeprefix('http://'):12 for e in q35+q36};caps['109.22.128.145:8000']=8
    for path in [CAP_CONFIG,ROOT/'artifacts/glm53_terminal_round393_20261027/endpoint_caps.json',RUN/'endpoint_capacity.json']:
        d=read(path);d.setdefault('endpoint_caps',{}).update(caps);write(path,d)
    # Freeze a current infrastructure snapshot; keep all method code unchanged.
    ref=ROOT/'artifacts/qwen36_tb21_main_round443_20261031';src=RUN/'qwen36_terminal_source'
    shutil.copytree(ref/'terminal_source',src,symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    for name in ['tb21_cache_transport_round448.py','tb21_cached_image_round396.py','agentbay_key_pool_round395.py']:
        shutil.copy2(ROOT/'power_agent'/name,src/'power_agent'/name)
    coverage=read(ROOT/'artifacts/tb_image_probe_round396.json')['coverage']['covered']
    original=read(ref/'registration.json')['job']
    for seed in [111,777,888]:
        for policy in ['fixed_base','main_tb404']:
            if seed==111 and policy=='main_tb404':
                jobs.append(dict(id='qwen36_tb_main111_existing',model='qwen3.6',kind='native_tb',
                    folder=str(ref/'jobs/terminalbench_main_tb404_s111'),planned=89,observe_only=True,required=True));continue
            identifier=f'qwen36_tb_{policy}_s{seed}';folder=RUN/'jobs'/identifier
            j=copy.deepcopy(original);j.update(id=identifier,seed=seed,policy=policy,source_snapshot=str(src),
                agent_import_path='power_agent.tb21_registered_sampling_round335:RegisteredTerminalAgent' if policy=='fixed_base' else 'power_agent.tb21_progress_sampling_round355:ProgressSamplingAgent',
                attempt_limit=2,live_trial_limit=24,per_backend_live_trial_limit=12,preloaded_image_tasks=sorted(coverage),cache_transport_round448=True)
            jobs.append(dict(id=identifier,model='qwen3.6',kind='native_tb',native_job=j,folder=str(folder),
                endpoints=q36,planned=89,required=seed==111,priority=0 if seed==111 else 20,estimated_hours=6))
            write(folder/'job.json',j)
    # The already-prepared forty-scenario source retains the shared audio specialist.
    claw=ROOT/'artifacts/main_timeout_recovery_round451_20261031/qwen36_claw'
    plan=read(claw/'plan.json');assert len(plan['tasks']['clawarena'])==40
    for seed in [111,777,888]:
        for policy in ['fixed_base','main_claw404']:
            identifier=f'qwen36_claw_{policy}_s{seed}';folder=claw/'jobs'/f'clawarena_{policy}_s{seed}'
            command=[PY,'-u',str(ROOT/'scripts/run_main_ablation_round404.py'),'--model','Qwen/Qwen3.6-35B-A3B',
                '--run-dir',str(claw),'--benchmark','clawarena','--policy',policy,'--seed',str(seed),
                '--endpoints',','.join(q36),'--concurrency','12','--per-endpoint-cap','12','--gateway-port',str(30000+len(jobs))]
            jobs.append(dict(id=identifier,model='qwen3.6',kind='claw',folder=str(folder),command=command,
                planned=40,required=seed==111,priority=1 if seed==111 else 21,estimated_hours=5))
    # Existing GLM audio actors continue. Prioritize audio ahead of further seeds.
    glm=ROOT/'artifacts/glm_baselines_round403_20261027';g=read(glm/'plan.json')
    for j in g['jobs']:
        if 'audio' in j['id']:
            jobs.append(dict(id='glm_'+j['id'],model='glm',kind='glm_claw',folder=str(glm/'jobs'/j['id']),
                planned=21,required=True,observe_only=True,priority=0))
    g['max_physical_requests']=8;g['max_active_jobs']=6
    g['jobs'].sort(key=lambda j:(0 if 'audio' in j['id'] else 1 if j['benchmark']=='skillsbench' else 2))
    write(glm/'plan.json',g)
    # Renew the old eight-host completion window; old actors and scores are adopted.
    ep=ROOT/'artifacts/eight_node_round428_20261030/registration.json';eight=read(ep)
    eight['previous_window_start']=eight['start'];eight['start']=now-5*3600
    eight['window455_admission_deadline']=now+15*3600
    for j in eight['jobs']:
        if j.get('required') and not j.get('observe_only'):
            j.update(finish_required=True,max_starts=read(ROOT/'artifacts/eight_node_round428_20261030/status.json').get('attempts',{}).get(j['id'],0)+2)
        if not j.get('observe_only'):j['workers']=12
    write(ep,eight)
    reg=dict(at=now,admission_deadline=now+15*3600,target_hours=15,physical_caps=caps,
        endpoints=dict(qwen35=q35,qwen36=q36,glm=['http://109.22.128.145:8000']),
        max_active_groups={'qwen3.6':3,'qwen3.5':10,'glm':3},jobs=jobs,
        duplicate_policy='Retain completed full runs and all first-valid scores; fresh matched Qwen3.6 base explicitly authorized.',
        admission='Required comparisons first; extra seeds only when required jobs for that model are complete and estimate fits remaining window; running tasks drain.',
        note='Eight Qwen3.5 services plus two Qwen3.6 services and one separate GLM endpoint; physical cap is not measured utilization.')
    write(RUN/'registration.json',reg)
    # Retire only the old handoff parent to prevent launching a duplicate Claw main.
    st=read(ROOT/'artifacts/main_timeout_recovery_round451_20261031/status.json');pid=st.get('pid')
    if process_live(pid):
        args=(Path('/proc')/str(pid)/'cmdline').read_bytes()
        if b'queue_main_timeout_recovery_round451.py' in args and b'--run-tb' not in args:
            os.kill(pid,signal.SIGTERM);write(RUN/'handoff.json',dict(at=now,stopped_parent=pid,
                retained_tb_children=st.get('tb',{}),reason='Only replace Claw handoff; existing TB recovery children drain.'))
    env=environment();env.update(AGENTBAY_KEY_IDS=KEYS,TOKIO_WORKER_THREADS='2')
    with (RUN/'queue.log').open('a') as log:
        child=subprocess.Popen([PY,'-u',str(ROOT/'scripts/queue_experiments_round455.py')],cwd=ROOT,env=env,
            stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    write(RUN/'launch.json',dict(at=now,pid=child.pid));return reg

if __name__=='__main__':
    d=prepare();print(json.dumps(dict(jobs=len(d['jobs']),target_hours=d['target_hours'],deadline=d['admission_deadline'])))
