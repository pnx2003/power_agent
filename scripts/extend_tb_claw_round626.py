"""Complete a fixed fresh-seed TB/Claw batch without leaving an empty GPU queue."""
from collections import defaultdict
import copy
import fcntl
import os
from pathlib import Path
import signal
import time

from scripts import seed_expansion_round621 as infra
from scripts import explore_fcd_48h_round625 as previous
from scripts import prepare_fcd_refinement_round614 as preparation
from scripts.analyze_evidence_round593 import score_rows, paired
from scripts.queue_evidence_round593 import read, write, alive

D = infra.P/'tb_claw_extension_round626_20261119'
SEEDS = [2070, 2071, 2072]


def prepare():
    D.mkdir(parents=True, exist_ok=True)
    if (D/'registration.json').exists():
        return
    jobs = []
    preparation.D = D
    for seed in SEEDS:
        for domain, variants in [('tb', ['base', 'fcd']), ('claw', ['base', 'window2', 'window3'])]:
            for variant in variants:
                source = previous.source(domain, 'base' if variant=='base' else 'fcd')
                original = read(source/'job.json')
                name = f'{domain}_{variant}_s{seed}_round626'
                workers = 2
                changes = dict(endpoint=infra.ENDPOINT, endpoints=[infra.ENDPOINT],
                    endpoint_caps538={infra.ENDPOINT:12}, concurrency=workers,
                    live_trial_limit=workers, per_backend_live_trial_limit=workers,
                    environment_preparation_limit=2, runner_script='run_priority_job_round593.py',
                    omni_api_base552='http://127.0.0.1:18912/v1',
                    embedding_url='http://127.0.0.1:19851/v1')
                if domain=='claw' and variant=='window3':
                    profile=copy.deepcopy(original['progress_profile'])
                    profile['window']=3
                    changes['progress_profile']=profile
                row=preparation.clone(source,name,seed,23000+len(jobs),changes=changes)
                row.update(domain=domain,variant=variant,arm='base' if variant=='base' else 'fcd',
                    workers=workers,stage='fixed_confirmation',priority=0)
                jobs.append(row)
    write(D/'protocol.json',dict(at=time.time(),seeds=SEEDS,
        model='Qwen/Qwen3.5-35B-A3B',sampling_unit='Public-feedback-conditioned thought/action decoding within a trajectory.',
        methods=dict(tb=['base','original_fcd'],claw=['base','original_window2','original_window3']),
        budget='Original full task rosters, model weights, prompts, evaluators, tools and per-task budgets; concurrency and endpoints restored.',
        analysis='Report every fresh seed and each complete fixed three-seed cohort, including negative and zero differences. Separate the fresh cohort from historical results.',
        completion='Finish the fixed batch regardless of intermediate significance. No automatic seed substitution. Stop inference services when the batch finishes or cannot make progress.',
        paused_history='Previously user-paused TB seeds111/333 remain paused; this batch uses fresh seeds.'))
    write(D/'registration.json',dict(jobs=jobs))


def report(jobs,counts):
    comparisons={}
    for domain,variants in [('tb',['fcd']),('claw',['window2','window3'])]:
        for variant in variants:
            selected=[j for j in jobs if j['domain']==domain and j['variant'] in ['base',variant]]
            complete=all(counts[j['id']]==j['planned'] for j in selected)
            value=paired({j['seed']:score_rows(j) for j in selected if j['variant']==variant},
                         {j['seed']:score_rows(j) for j in selected if j['variant']=='base'}) if complete else None
            comparisons[f'{domain}_{variant}']=dict(complete=complete,comparison=value)
    write(D/'results.json',dict(at=time.time(),comparisons=comparisons,
        jobs=[dict(id=j['id'],completed=counts[j['id']],planned=j['planned']) for j in jobs]))


def main():
    prepare()
    stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    with (D/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        jobs=read(D/'registration.json')['jobs']
        history=read(D/'job_history.json')
        started=time.time()
        last_report=0
        reason='requested_stop'
        services={name:read(infra.D/(name+'_supervisor.json')).get('supervisor_pid',0)
                  for name in ['local_model','pool','audio']}
        try:
            while not stopping:
                counts={j['id']:len(score_rows(j)) for j in jobs}
                active={j['id'] for j in jobs if alive(read(Path(j['folder'])/'supervisor.json').get('supervisor_pid',0))}
                pool=read(infra.D/'pool/status.json')
                ready=time.time()-pool.get('at',0)<60 and pool.get('nodes',{}).get('http://127.0.0.1:18610',{}).get('ready',False)
                pending=[j for j in jobs if counts[j['id']]<j['planned']]
                if not pending:
                    reason='fixed_batch_complete'
                    break
                occupied=defaultdict(int)
                for j in pending:
                    if j['id'] in active:occupied[j['domain']]+=j['workers']
                eligible=[j for j in pending if j['id'] not in active and history.get(j['id'],{}).get('launches',0)<3]
                for j in eligible:
                    if not ready or occupied[j['domain']]+j['workers']>8 or sum(occupied.values())+j['workers']>18:
                        continue
                    h=history.get(j['id'],{})
                    if time.time()<h.get('retry_at',0):continue
                    pid=previous.launch(j)
                    history[j['id']]=dict(launches=h.get('launches',0)+1,retry_at=time.time()+120,supervisor_pid=pid)
                    active.add(j['id'])
                    occupied[j['domain']]+=j['workers']
                write(D/'job_history.json',history)
                write(D/'status.json',dict(at=time.time(),manager_pid=os.getpid(),model_ready=bool(ready),
                    occupied_trials=dict(occupied),pool=pool,
                    jobs=[dict(id=j['id'],completed=counts[j['id']],planned=j['planned'],running=j['id'] in active) for j in jobs]))
                if time.time()-last_report>300:
                    report(jobs,counts)
                    last_report=time.time()
                if not active and not eligible:
                    reason='workers_exhausted_retries'
                    break
                if not ready and time.time()-started>900 and not alive(services['local_model']):
                    reason='model_service_exited'
                    break
                while True:
                    try:
                        pid,_=os.waitpid(-1,os.WNOHANG)
                        if not pid:break
                    except ChildProcessError:break
                time.sleep(20)
        finally:
            for j in jobs:
                pid=read(Path(j['folder'])/'supervisor.json').get('supervisor_pid',0)
                if alive(pid):os.kill(pid,signal.SIGTERM)
            for pid in services.values():
                if pid and alive(pid):os.kill(pid,signal.SIGTERM)
            counts={j['id']:len(score_rows(j)) for j in jobs}
            report(jobs,counts)
            write(D/'finished.json',dict(at=time.time(),reason=reason))


if __name__=='__main__':
    main()
