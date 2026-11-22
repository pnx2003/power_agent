"""Bounded public-feedback development, frozen comparisons, and timed cleanup."""
import copy
import fcntl
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import threading
import time

from scripts import prepare_fcd_refinement_round614 as preparation
from scripts.queue_evidence_round593 import alive, read, write
from scripts.analyze_evidence_round593 import score_rows, paired

R = preparation.R
P = preparation.P
D = P / 'fcd_12h_round615_20261116'
PY = R / 'artifacts/clawarena_team_env_round305/bin/python'
SEEDS = dict(skills=[0,111,333], claw=[0,111,333], automation=[222,333,444], tb=[0,2027,2028])
ABLATION_SEED = dict(skills=333, claw=0, automation=222, tb=2027)
MODES = ['no_error','no_loop','constant_intensity','temperature_only','presence_only']
BENCHMARK = dict(skills='skillsbench', claw='clawarena_audio', automation='automationbench', tb='terminalbench')
DOMAIN = {v:k for k,v in BENCHMARK.items()}


def row(folder, bench, stage, variant, seed=None):
    folder = Path(folder)
    spec = read(folder / 'job.json')
    return dict(id=folder.name, folder=str(folder), spec=str(folder/'job.json'),
                benchmark=BENCHMARK[bench], domain=bench, stage=stage, variant=variant,
                seed=spec['seed'] if seed is None else seed, planned=len(spec['tasks']), priority=0)


def original(bench, arm, seed):
    if bench == 'automation':
        return P / (f'jobs/auto_fcd_s{seed}' if arm=='fcd' else f'remaining_bench_controls609/jobs/auto_base_s{seed}_round609')
    if bench == 'skills':
        if seed == 0:
            return P / f'seed0_round605/jobs/skills_{arm}_s0_round605'
        if seed == 111:
            return P / f'skills_seed111_full599/jobs/skills_{arm}_s111_round599'
        return P / ('jobs/skills_fcd_s333' if arm=='fcd' else 'jobs/skills_matched_static_s333')
    if bench == 'claw':
        if arm == 'fcd':
            return P / ('paired_controls608/jobs/claw_window2_s0_round608' if seed==0 else f'fcd_refinement_round614/jobs/claw_window2_s{seed}_round614')
        return P / (f'environment_repair607/jobs/claw_base_s{seed}_round607' if seed in (0,111) else 'claw_base597/jobs/claw_base_s333_round597')
    return P / (f'remaining_bench_controls609/jobs/tb_{arm}_s0_round609' if seed==0 else f'tb_seed_refresh_20261116/jobs/tb_{arm}_s{seed}_refresh')


def clone(source, bench, variant, seed, tasks=None, config=None, mode='main', stage='development'):
    name = f'{bench}_{variant}_{stage}_s{seed}_round615'
    folder = D / 'jobs' / name
    if not (folder / 'job.json').exists():
        registration = read(D/'registration.json').get('jobs', [])
        port = 19600 + len({j['id'] for j in registration}) + len(list((D/'jobs').glob('*/job.json')))
        preparation.D = D
        changes = {}
        if config:
            changes.update(selective_feedback615=config, selective_ablation615=mode)
            if bench == 'tb':
                changes.update(agent_import_path='power_agent.tb21_selective_entry_round615:SelectiveTerminalAgent',
                               policy_overrides=dict(selective615=config, component615=mode, window=config['window']))
        preparation.clone(source, name, seed, port, tasks=tasks, changes=changes)
    return row(folder, bench, stage, variant, seed)


def prepare():
    if (D/'protocol.json').exists():
        return
    (D/'jobs').mkdir(exist_ok=True)
    if not (D/'pool').exists():
        (D/'pool').symlink_to(P/'pool', target_is_directory=True)
    jobs, development = [], {}
    for bench in SEEDS:
        for arm in ['fcd','base']:
            jobs.extend(row(original(bench,arm,s),bench,'incumbent',arm,s) for s in SEEDS[bench])
        if bench in ('automation','skills'):
            old = read(P/'fcd_refinement_round614/protocol.json')
            development[bench] = old['development'][bench]
            for arm in ['base','current']:
                jobs.append(row(P/f"fcd_refinement_round614/jobs/{bench}_{arm}_dev_s{development[bench]['seed']}_round614",bench,'development',arm))
        else:
            all_tasks = sorted(read(original(bench,'fcd',SEEDS[bench][0])/'job.json')['tasks'])
            n = 8 if bench=='claw' else 12
            development[bench] = dict(seed=1717, tasks=[all_tasks[i*len(all_tasks)//n] for i in range(n)])
            for arm in ['base','current']:
                jobs.append(clone(original(bench,'base' if arm=='base' else 'fcd',SEEDS[bench][0]),bench,arm,1717,development[bench]['tasks']))
        for window in [1,2]:
            config = dict(window=window, error_streak=2, loop_repeats=2, delta=.35,
                          presence=.25, precision=.4, action_cooling=.1,
                          thought_anchor=.6, action_anchor=.6)
            jobs.append(clone(original(bench,'fcd',SEEDS[bench][0]),bench,f'selective_w{window}',
                              development[bench]['seed'],development[bench]['tasks'],config))
    legacy = read(P/'primary_first_20261116/ablation_registration.json')['jobs']
    for j in legacy:
        if j['id']=='claw_window2_s0_round608':
            continue  # This is the reused main hyperparameter variant, not its own ablation.
        bench = DOMAIN[j['benchmark']]
        jobs.append(row(j['folder'], bench, 'legacy_ablation', j['id']))
    for mode in ['no_loop','no_error_trigger','no_adaptive','temperature_only','presence_only']:
        source = P/f'remaining_bench_controls609/jobs/tb_{mode}_s0_round609'
        jobs.append(clone(source,'tb',mode,ABLATION_SEED['tb'],stage='legacy_ablation'))
    protocol = dict(at=time.time(), window=read(D/'window.json'), development=development,
                    variants=['selective_w1','selective_w2'], confirmation_seeds=SEEDS,
                    ablation_seeds=ABLATION_SEED,
                    selection='Select one candidate per benchmark only after all four development arms finish. It must strictly exceed both incumbent and Base on the complete fixed development roster. Freeze before full evaluation. Otherwise retain incumbent and report failure to improve.',
                    development_cutoff_hours=4, last_admission_hours=11, hard_deadline_hours=12,
                    budget='Original model, prompts, tools, scoring, and per-task token/step/time budgets unchanged. Only public feedback controls decoding.',
                    controls='All previous named controls retained. Claw window2 is the incumbent hyperparameter variant and is not compared against itself as an ablation. A promoted candidate additionally receives five matched component removals on one fixed seed. Single-seed controls are not three-seed experiments.',
                    inference='Unmodified two-sided 95% paired seed/task cluster bootstrap. All three full task rosters required for main result. No significance-driven stopping. Report every candidate and every valid zero.',
                    history='Reused seed sets and prior window2 observations are historical choices, not a claim of preregistration or independent unseen confirmation. Development and new full-roster evaluation are separate; overlap with historically observed tasks limits independence.',
                    objective='Aim for FCD above Base and all controls; success requires actual complete paired evidence and positive confidence bounds, never edited intervals.')
    write(D/'protocol.json',protocol)
    write(D/'registration.json',dict(jobs=list({j['id']:j for j in jobs}.values())))
    write(D/'decisions.json',{})


def evaluate(jobs, counts, decisions):
    protocol = read(D/'protocol.json')
    for bench in SEEDS:
        if bench in decisions:
            continue
        dev = [j for j in jobs if j['domain']==bench and j['stage']=='development']
        complete = all(counts.get(j['id'],0)>=j['planned'] for j in dev)
        if not complete:
            if time.time()-protocol['window']['start_epoch']>=4*3600:
                decisions[bench]=dict(status='development_incomplete_retain_incumbent',at=time.time())
            continue
        values = {j['variant']:score_rows(j) for j in dev}
        tasks = protocol['development'][bench]['tasks']
        if not all(set(tasks).issubset(v) for v in values.values()):
            continue
        means = {k:sum(v[t][0] for t in tasks)/sum(v[t][1] for t in tasks) for k,v in values.items()}
        winner=max(protocol['variants'],key=lambda v:means[v])
        qualified=means[winner]>max(means['base'],means['current'])
        decisions[bench]=dict(at=time.time(),means=means,winner=winner,status='frozen_for_confirmation' if qualified else 'no_development_improvement_retain_incumbent')
        if qualified:
            selected=next(j for j in dev if j['variant']==winner)
            config=read(Path(selected['spec']))['selective_feedback615']
            for seed in SEEDS[bench]:
                jobs.append(clone(original(bench,'fcd',seed),bench,winner,seed,config=config,stage='confirmation'))
            for mode in MODES:
                jobs.append(clone(original(bench,'fcd',ABLATION_SEED[bench]),bench,winner+'_'+mode,ABLATION_SEED[bench],config=config,mode=mode,stage='matched_ablation'))
        write(D/'registration.json',dict(jobs=jobs))
        write(D/'decisions.json',decisions)
    write(D/'decisions.json',decisions)


def report(jobs, counts, decisions, final=False, output=None):
    results={}
    for bench in SEEDS:
        confirmation=[j for j in jobs if j['domain']==bench and j['stage']=='confirmation']
        main=confirmation or [j for j in jobs if j['domain']==bench and j['stage']=='incumbent' and j['variant']=='fcd']
        base=[j for j in jobs if j['domain']==bench and j['stage']=='incumbent' and j['variant']=='base']
        def group(rows):
            return {j['seed']:score_rows(j) for j in rows}
        def seed_summary(rows):
            result={}
            for j in rows:
                values=score_rows(j)
                result[str(j['seed'])]=dict(completed=len(values),planned=j['planned'],
                    observed_score=sum(x[0] for x in values.values())/sum(x[1] for x in values.values()) if values else None,
                    complete=len(values)==j['planned'],folder=j['folder'])
            return result
        full=all(counts.get(j['id'],0)>=j['planned'] for j in main+base)
        comparison=paired(group(main),group(base)) if full else None
        controls=[]
        for control in [j for j in jobs if j['domain']==bench and j['stage'] in ('matched_ablation','legacy_ablation')]:
            matched=[j for j in main if j['seed']==control['seed']]
            complete=bool(matched) and counts.get(control['id'],0)>=control['planned'] and all(counts.get(j['id'],0)>=j['planned'] for j in matched)
            controls.append(dict(id=control['id'],stage=control['stage'],seed=control['seed'],complete=complete,
                                 comparison=paired(group(matched),group([control])) if complete else None))
        def positive(value):
            return bool(value and value.get('delta_mean',0)>0 and value.get('paired_cluster_bootstrap95',[-1])[0]>0)
        results[bench]=dict(configuration='selective615' if confirmation else 'incumbent',
                           main_complete=full,fcd_by_seed=seed_summary(main),base_by_seed=seed_summary(base),
                           base_comparison=comparison,controls=controls,
                           target_met=full and positive(comparison) and bool(controls) and all(c['complete'] and positive(c['comparison']) for c in controls))
    write(D/(output or ('final_report.json' if final else 'results.json')),dict(at=time.time(),final=final,benchmarks=results,decisions=decisions,
          all_benchmarks_target_met=all(v['target_met'] for v in results.values()),
          interval_note='Nominal two-sided 95% paired bootstrap; exploratory method development and multiple comparisons limit inferential strength. Bounds are never modified.'))


def main():
    from scripts.assess_automation_tuning_round493 import outcomes
    from scripts.queue_paper_gaps_round579 import progress
    prepare()
    window=read(D/'window.json')
    jobs=read(D/'registration.json')['jobs']
    decisions=read(D/'decisions.json')
    env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    env.update(PYTHONPATH=str(R)+':/cpfs01/pnx/terminal-bench-2-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL',LITELLM_LOCAL_MODEL_COST_MAP='True')
    children,empty,retry,last_counts={},{},{},{}
    completed_counts={}
    last_report=0
    def count(j):
        if j['id'] in completed_counts:
            return completed_counts[j['id']]
        n=len(outcomes(Path(j['folder']))) if j['benchmark']=='automationbench' else progress(j)
        if n>=j['planned']:
            completed_counts[j['id']]=n
        return n
    def cleanup(reason):
        stopped=[]
        states=[Path(j['folder'])/'supervisor.json' for j in list(jobs)]
        states += [P/'primary_first_20261116/queue_supervisor.json',D/'local_model_supervisor.json']
        for state in states:
            pid=read(state).get('supervisor_pid',0)
            if alive(pid):
                try:
                    os.kill(pid,signal.SIGTERM);stopped.append(dict(state=str(state),pid=pid))
                except ProcessLookupError:
                    pass
        write(D/'cleanup.json',dict(at=time.time(),reason=reason,stopped=stopped))
        return stopped
    timer=threading.Timer(max(0,window['deadline_epoch']-time.time()),cleanup,args=('hard_deadline',))
    timer.daemon=True
    timer.start()
    with (D/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while time.time()<window['deadline_epoch']:
            counts={j['id']:count(j) for j in jobs}
            for name,p in list(children.items()):
                if p.poll() is not None:
                    p.wait();del children[name]
                    empty[name]=empty.get(name,0)+1 if counts.get(name,0)==last_counts.get(name,0) else 0
                    retry[name]=time.time()+90
            evaluate(jobs,counts,decisions)
            pool=read(P/'pool/status.json')
            ready=[url for url,node in pool.get('nodes',{}).items() if node.get('ready')] if time.time()-pool.get('at',0)<90 else []
            external={j['id'] for j in jobs if j['id'] not in children and alive(read(Path(j['folder'])/'supervisor.json').get('supervisor_pid',0))}
            eligible=[]
            for j in jobs:
                stage=j['stage'];bench=j['domain']
                if counts.get(j['id'],0)>=j['planned'] or j['id'] in children or j['id'] in external or empty.get(j['id'],0)>=2 or time.time()<retry.get(j['id'],0):
                    continue
                if stage=='development' and bench in decisions:
                    continue
                if stage in ('legacy_ablation','matched_ablation') and bench not in decisions:
                    continue
                if stage=='legacy_ablation' and bench in ('skills','claw') and not all(counts.get(k['id'],0)>=k['planned'] for k in jobs if k['domain']==bench and k['stage']=='incumbent' and k['variant']=='fcd'):
                    continue
                priority={'confirmation':0,'development':1,'incumbent':2,'matched_ablation':3,'legacy_ablation':4}[stage]
                eligible.append((priority,bench,j))
            # Alternate benchmarks within each stage; the shared model pool enforces the physical cap.
            eligible.sort(key=lambda x:(x[0],sum(k['domain']==x[2]['domain'] for k in jobs if k['id'] in children or k['id'] in external),counts.get(x[2]['id'],0)/x[2]['planned']))
            capacity=max(0,len(ready)*4+2-len(children)-len(external)) if ready else 0
            if time.time()-window['start_epoch']>=11*3600:
                capacity=0
            for _,__,j in eligible[:capacity]:
                folder=Path(j['folder'])
                (folder/'pause_experiment612.json').unlink(missing_ok=True)
                registered=read(Path(j['spec']))
                runner=registered.get('runner_script') or ('run_priority_job_round615.py' if registered.get('selective_feedback615') else 'run_priority_job_round593.py')
                with (folder/'dispatch.log').open('ab') as log:
                    children[j['id']]=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(folder/'supervisor.json'),'--',str(PY),str(R/'scripts'/runner),'--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
                last_counts[j['id']]=counts.get(j['id'],0)
            rows=[dict(id=j['id'],domain=j['domain'],stage=j['stage'],completed=counts.get(j['id'],0),planned=j['planned'],running=j['id'] in children or j['id'] in external,empty_exits=empty.get(j['id'],0)) for j in jobs]
            write(D/'status.json',dict(at=time.time(),deadline_epoch=window['deadline_epoch'],ready_nodes=ready,
                  active_native_requests=sum(n.get('active',0) for n in pool.get('nodes',{}).values()),native_capacity=12*len(ready),running_jobs=len(children)+len(external),jobs=rows))
            if time.time()-last_report>=600:
                report(jobs,counts,decisions);last_report=time.time()
            if all(j['domain'] in decisions for j in jobs) and all(r['completed']>=r['planned'] or r['empty_exits']>=2 for r in rows if r['stage']!='development'):
                break
            time.sleep(30)
        # Stop only experiment supervisors registered for this campaign and its local model.
        timer.cancel()
        stopped=cleanup('campaign_finished')
        counts={j['id']:count(j) for j in jobs}
        report(jobs,counts,decisions,final=True)
        write(D/'finished.json',dict(at=time.time(),reason='deadline' if time.time()>=window['deadline_epoch'] else 'all_jobs_finished_or_exhausted',stopped=stopped))


if __name__=='__main__':
    main()
