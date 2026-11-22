"""Persistent nine-evaluation queue, plus three disjoint calibration stages.

48 hours is a completion target, never a reason to cut benchmark tasks or
silently truncate a running trial. Existing experiment processes are retained.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_paper_baselines_round402 import RUN,CAL,PY,CONFIRM,write


def add_replications(plan):
    if any(j.get('replication_of_our_method') for j in plan['jobs']):return plan
    primary=json.loads((CONFIRM/'plan.json').read_text())
    profile=next(j['progress_profile'] for j in primary['skills_jobs'] if j['policy']=='typed_adaptive_stall')
    for index,bench in enumerate(['terminalbench','skillsbench','clawarena']):
        original=next(j for j in plan['jobs'] if j['benchmark']==bench and j['policy']=='gwa_author')
        job=dict(original,id=bench+'_our_method_s222',policy='typed_adaptive_stall',seed=222,
            replication_of_our_method=True,counted_in_nine_evaluations=False,concurrency=8,
            progress_profile=profile,shared_physical_slots=True,port=19980+index)
        folder=RUN/'jobs'/job['id'];job['sentry_playbook_path']=str(folder/'unused_playbook.json')
        write(folder/'job.json',job);plan['jobs'].append(job)
    plan['followup_replications']=dict(seed=222,jobs=3,gate='all nine baselines finished before 48h; otherwise remain queued')
    write(RUN/'plan.json',plan)
    return plan


def prepare():
    path=RUN/'plan.json'
    if path.exists():return json.loads(path.read_text())
    tasks=dict(terminalbench=list(json.loads((CONFIRM/'terminal_source/templates.json').read_text())),
        skillsbench=json.loads((CONFIRM/'plan.json').read_text())['skills_jobs'][0]['tasks'],
        clawarena=json.loads((ROOT/'artifacts/clawarena_phase_exploration_round367_20261025/plan.json').read_text())['all_tasks'])
    for names in tasks.values():random.Random(111).shuffle(names)
    keys={'147':['9a2e2d','94825e','f16e72'],'160':['600b0c','580916','798cc7']}
    jobs=[]
    for policy in ['calibration_actor','sentry_author','gwa_author','sentinel_author']:
        for bench,names in tasks.items():
            index=len(jobs);host='147' if index%2==0 else '160'
            folder=RUN/'jobs'/(bench+'_'+policy+'_s111')
            job=dict(id=folder.name,benchmark=bench,policy=policy,seed=111,tasks=names,
                endpoint='http://109.22.128.'+host+':18600',key_ids=keys[host],
                actor_temperature=.7,total_output_budget=1000000000,
                embedding_url='http://127.0.0.1:19851/v1',port=19900+index,
                sentry_playbook_path=str(folder/'playbook.json'),
                calibration_path=str(RUN/'calibration'/bench/'monitor.pkl'),
                concurrency=1 if policy=='sentry_author' else 4,
                phase='queued',model='Qwen3.5-35B-A3B',
                environment_image='imgc-0a9mg5mbmb15pawcw' if bench=='terminalbench' else
                    'imgc-0ab5te9uyhwdo7lfe' if bench=='skillsbench' else None)
            if policy=='calibration_actor':
                job.update(calibration_collect=True,counted_in_nine_evaluations=False)
                if bench=='terminalbench':job['tasks']=sorted(p.name for p in (CAL/bench).iterdir())
                elif bench=='skillsbench':
                    job.update(tasks=[r['task'] for r in json.loads((CAL/'skills_template.json').read_text())],
                        skills_template_path=str(CAL/'skills_template.json'),task_archive_path=str(CAL/'skills_tasks.tar.gz'))
                else:
                    job.update(tasks=json.loads((CAL/'clawarena/tests.json').read_text())['scenario_ids'],
                        dataset_path=str(CAL/'clawarena'))
            else:job['counted_in_nine_evaluations']=True
            if policy=='sentry_author':job['memory_protocol']='two independent serial online streams, seed111; isolated playbooks'
            write(folder/'job.json',job);jobs.append(job)
    RUN.mkdir(parents=True,exist_ok=True)
    for name in ['assets','skills_template.json']:
        target=RUN/name
        if not target.exists():target.symlink_to(CONFIRM/name,target_is_directory=name=='assets')
    plan=dict(created=time.time(),target_hours=48,coordinator_location=str(ROOT),
        remote_inference_hosts=['109.22.128.147','109.22.128.160'],evaluation_jobs=9,
        calibration_jobs=3,evaluation_units=dict(terminalbench=267,skillsbench=243,clawarena=57),
        distillation_included=False,source_faithfulness='author engines with benchmark I/O adapters; adaptations in protocol.md',
        jobs=jobs)
    write(path,plan)
    return plan


def calibration(bench,plan):
    jobs=[j for j in plan['jobs'] if j['policy']=='calibration_actor' and j['benchmark']==bench]
    rows=[]
    for job in jobs:
        rows.extend(calibration_rows(bench,RUN/'jobs'/job['id']))
    rows=list({r['task_id']:r for r in rows if len(json.loads(Path(r['trace']).read_text()))>=4}.values())
    destination=RUN/'calibration'/bench
    write(destination/'healthy_manifest.json',rows)
    finished=all(json.loads((RUN/'jobs'/j['id']/'status.json').read_text()).get('phase') in ['finished','needs_attention']
        if (RUN/'jobs'/j['id']/'status.json').exists() else False for j in jobs)
    if len(rows)>=120 or (finished and len(rows)>=100):
        if not (destination/'monitor.pkl').exists():
            from power_agent.sentinel_author_round401 import fit_calibration
            evaluation=next(j['tasks'] for j in plan['jobs'] if j['benchmark']==bench and j['policy']=='sentinel_author')
            fit_calibration(destination/'healthy_manifest.json',destination/'monitor.pkl',evaluation)
            write(destination/'status.json',dict(phase='fitted',healthy=len(rows),evaluation_tasks_used=False))
    return len(rows)


def calibration_rows(bench,folder):
    rows=[]
    if bench=='terminalbench':
        scores=folder/'terminal_scores.json'
        if scores.exists():
            data=json.loads(scores.read_text())
            for task,value in data['scores'].items():
                if value!=1:continue
                directory=Path(data['selected_outcomes'][task]).parent
                traces=list(directory.rglob('public_calibration_trace.json'))
                if traces:rows.append(dict(task_id=task,healthy_verified=True,trace=str(traces[0])))
    elif bench=='skillsbench':
        manifest=folder/'manifest.json'
        if manifest.exists():
            for row in json.loads(manifest.read_text())['rows']:
                trace=folder/'public_calibration_traces'/(row['task']+'.json')
                if row.get('valid') and row.get('reward')==1 and trace.exists():
                    rows.append(dict(task_id=row['task'],healthy_verified=True,trace=str(trace)))
    else:
        for path in (folder/'runs').rglob('metadata.json'):
            value=json.loads(path.read_text());task=value.get('scenario_id')
            trace=folder/'public_calibration_traces'/(str(task)+'.json')
            metrics=value.get('metrics',value)
            if metrics.get('rounds_total')==1 and metrics.get('rounds_passed')==1 and trace.exists():
                rows.append(dict(task_id=task,healthy_verified=True,trace=str(trace)))
    return rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true')
    parser.add_argument('--workers',type=int,default=9);args=parser.parse_args()
    plan=add_replications(prepare())
    from power_agent.qwen_two_node_round411 import job_routes
    plan['jobs']=[job_routes(job) for job in plan['jobs']]
    plan['remote_inference_hosts']=[]
    plan['surviving_qwen_inference']='http://127.0.0.1:18600'
    write(RUN/'plan.json',plan)
    for job in plan['jobs']:
        write(RUN/'jobs'/job['id']/'job.json',job)
    if not args.run:
        print(json.dumps(dict(plan=str(RUN/'plan.json'),evaluations=9,calibration_stages=3,
            evaluations_by_benchmark=plan['evaluation_units'])));return
    with (RUN/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        from scripts.shared_endpoint_actor_reservations import process_live
        class Adopted:
            def __init__(self,pid):self.pid=pid
            def poll(self):return None if process_live(self.pid) else 0
        previous=RUN/'queue_status.json'
        old=json.loads(previous.read_text()) if previous.exists() else {}
        active={name:Adopted(pid) for name,pid in old.get('active',{}).items() if process_live(pid)}
        started=old.get('started',time.time());attempts={}
        while True:
            for name,child in list(active.items()):
                if child.poll() is not None:del active[name]
            healthy={}
            for bench in ['terminalbench','skillsbench','clawarena']:
                try:healthy[bench]=calibration(bench,plan)
                except Exception as error:
                    write(RUN/'calibration'/bench/'error.json',dict(error=repr(error),at=time.time()))
            baseline_done=[]
            for job in plan['jobs']:
                if job.get('superseded_round407'):continue
                state_path=RUN/'jobs'/job['id']/'status.json'
                if job.get('counted_in_nine_evaluations') and state_path.exists() and json.loads(state_path.read_text()).get('phase')=='finished':
                    baseline_done.append(job['id'])
            done=[];failed=[]
            for job in plan['jobs']:
                if job.get('superseded_round407'):continue
                folder=RUN/'jobs'/job['id'];state_path=folder/'status.json'
                state=json.loads(state_path.read_text()) if state_path.exists() else {}
                # The fitted, disjoint monitor already satisfies calibration.
                # Spend surviving compute on evaluations rather than top-ups.
                if job['policy']=='calibration_actor' and Path(job['calibration_path']).exists():
                    done.append(job['id']);continue
                if state.get('phase')=='finished':done.append(job['id']);continue
                if job['id'] in active:continue
                if attempts.get(job['id'],0)>=2:
                    if time.time()-state.get('finished',0)<180:failed.append(job['id']);continue
                    attempts[job['id']]=0
                if len(active)>=args.workers:continue
                if job.get('replication_of_our_method') and (len(baseline_done)!=9 or time.time()>started+48*3600):continue
                if job.get('replication_of_our_method') and (ROOT/'artifacts/main_ablation_round404_20261027/allocation.json').exists() and not (ROOT/'artifacts/main_ablation_round404_20261027/all_ablations_complete.json').exists():continue
                if job['policy']=='sentinel_author' and not Path(job['calibration_path']).exists():continue
                if state.get('phase')=='needs_attention' and time.time()-state.get('finished',0)<120:continue
                log=(folder/'coordinator.log').open('a')
                child=subprocess.Popen([str(PY),str(ROOT/'scripts/run_paper_baselines_round402.py'),
                    '--job',str(folder/'job.json')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL);log.close()
                active[job['id']]=child;attempts[job['id']]=attempts.get(job['id'],0)+1
            write(RUN/'queue_status.json',dict(at=time.time(),started=started,target_finish=started+48*3600,
                active={name:child.pid for name,child in active.items()},finished=done,needs_attention=failed,
                healthy_calibration_counts=healthy,elapsed_hours=(time.time()-started)/3600,
                evaluation_jobs=9,calibration_jobs=3))
            if len(done)==sum(not j.get('superseded_round407') for j in plan['jobs']):break
            if not active and failed:
                # Keep pending dependencies visible; never label them finished.
                write(RUN/'queue_attention.json',dict(failed=failed,at=time.time()))
            time.sleep(30)


if __name__=='__main__':main()
