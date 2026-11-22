"""Bounded decoding development and fixed three-seed confirmation over 48 hours."""
from collections import defaultdict
import fcntl
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import time

from scripts import seed_expansion_round621 as infrastructure
from scripts import prepare_fcd_refinement_round614 as preparation
from scripts.audit_seed_triplets_round621 import inventory
from scripts.analyze_evidence_round593 import score_rows, paired
from scripts.queue_evidence_round593 import read, write, alive

R, P, PY = infrastructure.R, infrastructure.P, infrastructure.PY
D = P/'exploration48h_round625_20261118'
DOMAINS = ['tb', 'skills', 'claw']
DEVELOPMENT_SEEDS = [1721, 1722]
CONFIRMATION_SEEDS = [[2050, 2051, 2052], [2060, 2061, 2062]]
VARIANTS = {
    'selective_mild': dict(window=1, error_streak=2, loop_repeats=3, delta=.20,
        presence=.15, precision=.4, action_cooling=.05, thought_anchor=.6, action_anchor=.6),
    'selective_escape': dict(window=1, error_streak=2, loop_repeats=2, delta=.50,
        presence=.40, precision=.3, action_cooling=0., thought_anchor=.6, action_anchor=.6),
    'selective_cool': dict(window=1, error_streak=1, loop_repeats=3, delta=.15,
        presence=.10, precision=.25, action_cooling=.10, thought_anchor=.6, action_anchor=.6),
    'warm_selective': dict(window=1, error_streak=2, loop_repeats=3, delta=.20,
        presence=.15, precision=.4, action_cooling=.05, thought_anchor=.8, action_anchor=.6),
    'precision_focus': dict(window=1, error_streak=3, loop_repeats=4, delta=0.,
        presence=0., precision=.25, action_cooling=0., thought_anchor=.6, action_anchor=.6),
    'persistent_mild': dict(window=2, error_streak=2, loop_repeats=3, delta=.20,
        presence=.15, precision=.4, action_cooling=.05, thought_anchor=.6, action_anchor=.6),
}
WAVES = [list(VARIANTS)[:3], list(VARIANTS)[3:]]


def source(domain, arm):
    if domain == 'skills': return infrastructure.skills.originals()[111][arm]
    return infrastructure.old.original(domain, arm, 2027 if domain == 'tb' else 111)


def make(domain, variant, seed, tasks, stage, wave=0, family=None):
    name=f'{domain}_{variant}_{stage}_s{seed}_round625'
    folder=D/'jobs'/name
    if not (folder/'job.json').exists():
        original=source(domain, 'base' if variant=='base' else 'fcd')
        workers=1 if domain=='claw' else 2
        changes=dict(endpoint=infrastructure.ENDPOINT, endpoints=[infrastructure.ENDPOINT],
            endpoint_caps538={infrastructure.ENDPOINT:12}, concurrency=workers,
            live_trial_limit=workers,per_backend_live_trial_limit=workers,
            environment_preparation_limit=min(2,workers),
            omni_api_base552='http://127.0.0.1:18912/v1',embedding_url='http://127.0.0.1:19851/v1')
        if variant in VARIANTS:
            config=VARIANTS[variant]
            changes.update(selective_feedback615=config,selective_ablation615='main',
                           runner_script='run_priority_job_round615.py')
            if domain=='tb':
                changes.update(agent_import_path='power_agent.tb21_selective_entry_round615:SelectiveTerminalAgent',
                    policy_overrides=dict(selective615=config,component615='main',window=config['window']))
            if domain=='skills' and variant=='selective_mild':
                # Keep the established gateway; couple thought/action recovery in
                # this declared variant to avoid a second model request.
                skills=dict(read(original/'job.json')['skills509'])
                skills.update(single_call_recovery532=True, action_cooling=0.)
                changes['skills509']=skills
        preparation.D=D
        preparation.clone(original,name,seed,21000+len(list((D/'jobs').glob('*/job.json'))),tasks,changes)
    job=read(folder/'job.json')
    if domain=='tb' and variant in VARIANTS:
        snapshot=Path(job['source_snapshot'])/'power_agent'
        for module in ['tb21_selective_entry_round615.py','selective_feedback_round615.py']:
            shutil.copyfile(R/'power_agent'/module,snapshot/module)
    return dict(id=name,folder=str(folder),spec=str(folder/'job.json'),benchmark=job['benchmark'],
        domain=domain,arm='base' if variant=='base' else 'fcd',variant=variant,seed=seed,
        stage=stage,wave=wave,family=family,planned=len(job['tasks']),
        workers=job['concurrency'],priority=1 if stage=='development' else 0)


def prepare():
    D.mkdir(parents=True,exist_ok=True)
    if (D/'protocol.json').exists(): return
    start=time.time();old=read(infrastructure.D/'registration.json')['jobs'];jobs=[]
    for j in old:
        if j['stage']=='runtime_validation' or (j['domain']=='skills' and j['seed']==2030 and j['stage']=='new_seed'):
            jobs.append(dict(j,stage='runtime_validation' if j['stage']=='runtime_validation' else 'completion',
                variant=j['arm'],workers=1,priority=0,family=None))
        if j['domain']=='claw_selective' and '_confirmation_' in j['id']:
            jobs.append(dict(j,domain='claw',stage='legacy_confirmation',variant='selective_w2',
                             workers=1,priority=0,arm='fcd',family=None))
    tasks={}
    for domain in DOMAINS:
        roster=sorted(read(source(domain,'fcd')/'job.json')['tasks'])
        count=4 if domain=='claw' else 12
        tasks[domain]=[roster[(i*len(roster)//count+len(roster)//(2*count))%len(roster)] for i in range(count)]
        for seed in DEVELOPMENT_SEEDS:
            for variant in ['base','current',*WAVES[0]]:
                jobs.append(make(domain,variant,seed,tasks[domain],'development',wave=0))
    known=inventory()['automation'];a={};b={}
    for seed in [222,333,444,2026]:
        a[seed]=score_rows(read(known[seed]['fcd']/'job.json'))
        b[seed]=score_rows(read(known[seed]['base']/'job.json'))
    automation=paired(a,b)
    assert len(a)==4 and all(len(v)==600 for v in list(a.values())+list(b.values()))
    assert automation['paired_cluster_bootstrap95'][0]>0
    write(D/'protocol.json',dict(start_epoch=start,deadline_epoch=start+48*3600,
        development_admission_deadline=start+24*3600,development_completion_deadline=start+30*3600,
        confirmation_seeds=CONFIRMATION_SEEDS,
        development_seeds=DEVELOPMENT_SEEDS,development_tasks=tasks,variants=VARIANTS,waves=WAVES,
        unit='Public-feedback-conditioned thought/action decoding inside an interactive trajectory; no branching or outcome-verifier search.',
        objective='Improve each unsatisfied benchmark with at least three complete matched seeds and a positive two-sided 95% paired seed/task-cluster interval.',
        preserved='Original model weights, prompts, tools, skills, evaluator and per-task budgets. All valid outcomes, including zeros, retained.',
        automation=dict(skip_new_runs=True,complete_seeds=[222,333,444,2026],comparison=automation),
        selection='Complete both development seeds and all arms in a wave. Rank candidates by mean official reward. Require positive paired mean in each development seed and mean at least incumbent; ties use fixed variant order. Freeze ranked candidates before full confirmation.',
        fallback='At most two frozen candidate families; second family uses its predeclared fresh seeds only when the first complete family misses the target and at least 18h remain. If wave one had only one qualified candidate, finish the prespecified second development wave before ranking the fallback. Each candidate is frozen before its own full confirmation. Report every family and development candidate.',
        admission='At most eighteen declared live trials per ready node, six per benchmark per node. Defer new jobs when the measured model queue exceeds twelve per node.',
        target='Evaluate only complete fixed three-seed cohorts. All three seed differences positive and the unchanged 95% paired-cluster interval lower bound positive. No seed substitution or interval editing.',
        history='Old Claw selective_w2 confirmation reuses historical Base seeds0/111/333 and is labeled separately. Development tasks are historically exposed; new-seed confirmation does not imply unseen-task generalization.',
        stopping='Skip an already met benchmark after its fixed cohort completes. At the 48h deadline stop experiment workers, preserve results and report unfinished runs. No guarantee of positive outcomes.'))
    write(D/'registration.json',dict(jobs=jobs))
    write(D/'decisions.json',{})


def mean(rows): return sum(x[0] for x in rows.values())/sum(x[1] for x in rows.values())


def complete(j): return len(score_rows(j))==j['planned']


def comparison(rows):
    if not rows or not all(complete(j) for j in rows): return None
    return paired({j['seed']:score_rows(j) for j in rows if j['arm']=='fcd'},
                  {j['seed']:score_rows(j) for j in rows if j['arm']=='base'})


def target(value):
    return bool(value and len(value.get('paired_seeds',[]))>=3 and
        all(x>0 for x in value['delta_by_seed'].values()) and value['paired_cluster_bootstrap95'][0]>0)


def legacy_claw(jobs):
    rows=[j for j in jobs if j['stage']=='legacy_confirmation']
    if not rows or not all(complete(j) for j in rows): return None
    return paired({j['seed']:score_rows(j) for j in rows},
        {j['seed']:score_rows(read(infrastructure.old.original('claw','base',j['seed'])/'job.json')) for j in rows})


def freeze(jobs,domain,variant,family):
    for seed in CONFIRMATION_SEEDS[family]:
        for arm in ['base',variant]:
            jobs.append(make(domain,arm,seed,None,'confirmation',family=family))


def advance(jobs):
    protocol=read(D/'protocol.json');decisions=read(D/'decisions.json');now=time.time()
    for domain in DOMAINS:
        decision=decisions.setdefault(domain,{})
        legacy=legacy_claw(jobs) if domain=='claw' else None
        if target(legacy):
            decision.update(status='target_met_historical_claw_confirmation',comparison=legacy)
            continue
        if decision.get('ranked_candidates'):
            for family in [0,1]:
                cohort=[j for j in jobs if j['domain']==domain and j['stage']=='confirmation' and j['family']==family]
                result=comparison(cohort)
                if result:
                    decision.setdefault('confirmations',{})[str(family)]=dict(comparison=result,target_met=target(result))
                    if target(result):
                        decision.update(status='target_met',successful_family=family)
                        break
                    if family==0 and len(decision['ranked_candidates'])>1 and protocol['deadline_epoch']-now>18*3600:
                        other=[j for j in jobs if j['domain']==domain and j['stage']=='confirmation' and j['family']==1]
                        if not other:
                            freeze(jobs,domain,decision['ranked_candidates'][1],1)
                            decision['status']='second_frozen_candidate_confirmation'
                    elif family==0 and len(decision['ranked_candidates'])==1 and protocol['deadline_epoch']-now>18*3600:
                        development=[j for j in jobs if j['domain']==domain and j['stage']=='development']
                        if not any(j['wave']==1 for j in development) and now<protocol['development_admission_deadline']:
                            for seed in DEVELOPMENT_SEEDS:
                                for variant in WAVES[1]:
                                    jobs.append(make(domain,variant,seed,protocol['development_tasks'][domain],'development',wave=1))
                            decision['status']='fallback_development_wave'
                        elif any(j['wave']==1 for j in development) and all(complete(j) for j in development):
                            values={v:{j['seed']:mean(score_rows(j)) for j in development if j['variant']==v}
                                for v in dict.fromkeys(j['variant'] for j in development)}
                            means={v:statistics.mean(x.values()) for v,x in values.items()}
                            alternatives=[v for v in WAVES[1] if means[v]>=means['current'] and
                                all(values[v][seed]>values['base'][seed] for seed in DEVELOPMENT_SEEDS)]
                            alternatives.sort(key=lambda v:(-means[v],WAVES[1].index(v)))
                            decision.update(fallback_development_means=means,fallback_development_by_seed=values)
                            if alternatives:
                                decision['ranked_candidates'].append(alternatives[0])
                                decision['fallback_frozen_at']=now
                                freeze(jobs,domain,alternatives[0],1)
                                decision['status']='second_frozen_candidate_confirmation'
                            else:decision['status']='confirmation_failed_no_fallback_improvement'
            continue
        dev=[j for j in jobs if j['domain']==domain and j['stage']=='development']
        waves=sorted(set(j['wave'] for j in dev));wave=max(waves)
        if not all(complete(j) for j in dev): continue
        variants=list(dict.fromkeys(j['variant'] for j in dev))
        values={variant:{j['seed']:mean(score_rows(j)) for j in dev if j['variant']==variant} for variant in variants}
        means={v:statistics.mean(x.values()) for v,x in values.items()}
        candidates=[v for v in variants if v!='base' and means[v]>=means['current'] and
                    all(values[v][seed]>values['base'][seed] for seed in DEVELOPMENT_SEEDS)]
        candidates.sort(key=lambda v:(-means[v],variants.index(v)))
        decision.update(development_means=means,development_by_seed=values)
        if candidates:
            decision.update(status='frozen_for_confirmation',ranked_candidates=candidates,frozen_at=now)
            freeze(jobs,domain,candidates[0],0)
        elif wave==0 and now<protocol['development_admission_deadline']:
            for seed in DEVELOPMENT_SEEDS:
                for variant in WAVES[1]:
                    jobs.append(make(domain,variant,seed,protocol['development_tasks'][domain],'development',wave=1))
            decision['status']='second_development_wave'
        else:
            decision['status']='no_development_improvement'
    write(D/'decisions.json',decisions)
    write(D/'registration.json',dict(jobs=jobs))
    return decisions


def launch(j):
    # Reopening only unresolved trials preserves every valid completed score.
    infrastructure.reopen(dict(j,repair_concurrency622=j['workers']))
    spec=read(Path(j['spec']))
    runner=spec.get('runner_script') or ('run_priority_job_round615.py' if spec.get('selective_feedback615') else 'run_priority_job_round593.py')
    with (Path(j['folder'])/'dispatch.log').open('ab') as log:
        child=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),
            '--state',str(Path(j['folder'])/'supervisor.json'),'--',str(PY),str(R/'scripts'/runner),
            '--job',j['spec']],cwd=R,env=infrastructure.environment(),stdin=subprocess.DEVNULL,
            stdout=log,stderr=log,start_new_session=True)
    return child.pid


def report(jobs,decisions,final=False):
    status=read(D/'protocol.json');benchmarks={}
    for domain in DOMAINS:
        rows=[j for j in jobs if j['domain']==domain]
        details=[]
        for j in rows:
            values=score_rows(j)
            details.append(dict(id=j['id'],stage=j['stage'],variant=j['variant'],seed=j['seed'],
                completed=len(values),planned=j['planned'],score=mean(values) if values else None,
                complete=len(values)==j['planned'],folder=j['folder']))
        cohorts=[]
        for family in [0,1]:
            selected=[j for j in rows if j['stage']=='confirmation' and j['family']==family]
            value=comparison(selected)
            if value:
                cohorts.append(dict(family=family,seeds=CONFIRMATION_SEEDS[family],comparison=value,
                    fcd_mean=statistics.mean(mean(score_rows(j)) for j in selected if j['arm']=='fcd'),
                    base_mean=statistics.mean(mean(score_rows(j)) for j in selected if j['arm']=='base')))
        benchmarks[domain]=dict(decision=decisions.get(domain),jobs=details,complete_confirmation_cohorts=cohorts,
            best_complete_fcd_cohort=max(cohorts,key=lambda v:v['fcd_mean']) if cohorts else None)
    write(D/('final_results.json' if final else 'results.json'),dict(at=time.time(),final=final,
        deadline_epoch=status['deadline_epoch'],automation=status['automation'],benchmarks=benchmarks,
        all_targets_met=all(decisions.get(d,{}).get('status','').startswith('target_met') for d in DOMAINS),
        inference='Unchanged nominal two-sided 95% paired seed/task-cluster bootstrap. Bounded method selection and multiple comparisons remain exploratory; all tested families are retained.'))


def main():
    prepare();protocol=read(D/'protocol.json');stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    with (D/'service.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last_report=0
        while not stopping and time.time()<protocol['deadline_epoch']:
            infrastructure.launch_service('skills_assets',[PY,R/'scripts/skills_runtime_proxy_round408.py','--port','18849'])
            infrastructure.launch_service('pool',[PY,'-u','-m','scripts.seed_pool_round621'])
            infrastructure.launch_service('local_model',read(infrastructure.skills.C/'local_model_launch.json')['command'],
                dict(CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',SGLANG_DISABLE_CUDNN_CHECK='1',
                     SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK='0',TOKENIZERS_PARALLELISM='false',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
            infrastructure.launch_service('audio',[R/'artifacts/gemma_audio_round421_20261030/env/bin/python',R/'scripts/serve_gemma_audio_round552.py'],
                dict(CUDA_VISIBLE_DEVICES='7',GEMMA_MEMORY_FRACTION='.23',GEMMA_RUN_DIR=str(infrastructure.D/'gemma'),TOKENIZERS_PARALLELISM='false'))
            jobs=read(D/'registration.json')['jobs'];decisions=advance(jobs)
            active={j['id'] for j in jobs if alive(read(Path(j['folder'])/'supervisor.json').get('supervisor_pid',0))}
            counts={j['id']:len(score_rows(j)) for j in jobs};history=read(D/'job_history.json')
            for j in jobs:
                if j['id'] in active and counts[j['id']]<j['planned'] and decisions.get(j['domain'],{}).get('status','').startswith('target_met'):
                    os.kill(read(Path(j['folder'])/'supervisor.json')['supervisor_pid'],signal.SIGTERM)
                    active.remove(j['id'])
            pool=read(infrastructure.D/'pool/status.json')
            nodes=sum(bool(x.get('ready')) for x in pool.get('nodes',{}).values()) if time.time()-pool.get('at',0)<90 else 0
            occupied=defaultdict(int)
            for j in jobs:
                if j['id'] in active and counts[j['id']]<j['planned']: occupied[j['domain']]+=j['workers']
            candidates=sorted(jobs,key=lambda j:(j['priority'],j.get('wave',0),j['seed'],j['variant'],j['domain']))
            for j in candidates:
                domain=j['domain'];h=history.get(j['id'],{})
                if j['id'] in active or counts[j['id']]>=j['planned']:continue
                if decisions.get(domain,{}).get('status','').startswith('target_met'):continue
                if j['stage']=='development' and time.time()>=protocol['development_completion_deadline']:continue
                if not nodes or occupied[domain]+j['workers']>6*nodes or sum(occupied.values())+j['workers']>18*nodes:continue
                if pool.get('waiting_requests',0)>12*nodes:continue
                if h.get('launches',0)>=5 or time.time()<h.get('retry_at',0):continue
                if time.time()>protocol['deadline_epoch']-1800:continue
                try:pid=launch(j)
                except BlockingIOError:continue
                history[j['id']]=dict(launches=h.get('launches',0)+1,retry_at=time.time()+300,supervisor_pid=pid)
                active.add(j['id']);occupied[domain]+=j['workers']
            write(D/'job_history.json',history)
            write(D/'status.json',dict(at=time.time(),manager_pid=os.getpid(),deadline_epoch=protocol['deadline_epoch'],
                ready_nodes=nodes,occupied_trials=dict(occupied),pool=pool,
                jobs=[dict(id=j['id'],stage=j['stage'],domain=j['domain'],seed=j['seed'],variant=j['variant'],
                           completed=counts[j['id']],planned=j['planned'],running=j['id'] in active) for j in jobs]))
            if time.time()-last_report>=300:
                report(jobs,decisions);last_report=time.time()
            if all(decisions.get(d,{}).get('status','').startswith('target_met') for d in DOMAINS):break
            while True:
                try:
                    pid,_=os.waitpid(-1,os.WNOHANG)
                    if not pid:break
                except ChildProcessError:break
            time.sleep(30)
        jobs=read(D/'registration.json')['jobs']
        for j in jobs:
            pid=read(Path(j['folder'])/'supervisor.json').get('supervisor_pid',0)
            if alive(pid):os.kill(pid,signal.SIGTERM)
        report(jobs,read(D/'decisions.json'),final=True)
        write(D/'finished.json',dict(at=time.time(),reason='requested_stop' if stopping else
            'deadline' if time.time()>=protocol['deadline_epoch'] else 'all_fixed_cohort_targets_met'))


if __name__=='__main__':main()
