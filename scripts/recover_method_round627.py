"""Repair documented method-run faults while reusing the saved Base cohorts."""
import argparse
import collections
import copy
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

R = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(R))
from scripts.analyze_evidence_round593 import read, score_rows
from scripts.audit_tb_timeouts_round450 import read_outcome

P = R/'artifacts/qwen35_evidence_priority_round593_20261114'
D = R/'artifacts/method_recovery_round627_20261121'
PY = R/'artifacts/clawarena_team_env_round305/bin/python'
HOSTS = [f'http://109.22.128.{n}:18600' for n in [153,155,140,154,147]] + ['http://127.0.0.1:18610']
MODEL = 'Qwen/Qwen3.5-35B-A3B'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp627')
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    tmp.replace(path)


def epoch(value):
    return datetime.datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()


def tb_faults(folder):
    scores = read(folder/'terminal_scores.json')
    result = {}
    for task, ref in scores.get('selected_outcomes', {}).items():
        trial = Path(ref).parent
        requests = trial/'native_public_progress_requests_round225.jsonl'
        events = trial/'agent/cumulative_mcmc_events.jsonl'
        if not requests.exists() or not events.exists():
            continue
        starts = [epoch(json.loads(line)['at']) for line in requests.open()]
        samples = []
        for line in events.open():
            row = json.loads(line)
            if row['event'] == 'sample':
                samples.append(epoch(row['timestamp']))
        gaps = [min(t for t in starts if t > end)-end for end in samples if any(t > end for t in starts)]
        outcome = read_outcome(Path(ref))
        budget = outcome['actor_metadata']['metadata']['cumulative_mcmc_power'].get('sampling_budget_sec') or 900
        # Choose by the documented runtime fault, including successful outcomes.
        if sum(gaps) >= max(120, .15*budget) and max(gaps, default=0) >= 30:
            result[task] = dict(reason='substantial_pre_http_delay_with_native_admission_mismatch',
                cumulative_seconds=sum(gaps), longest_seconds=max(gaps), budget_seconds=budget,
                original_reward=scores['scores'][task], original_outcome=ref)
    return result


def gateway_faults(folder):
    result = {}
    calls = folder/'physical_calls.jsonl'
    if not calls.exists():
        return result
    for line in calls.open():
        row = json.loads(line)
        task = row.get('scenario')
        seconds = row.get('seconds') or 0
        usage = row.get('usage') or {}
        tokens = usage.get('completion_tokens') or 0
        failed = row.get('status') != 200
        stalled = seconds >= 300 and tokens <= 2048
        if task and (failed or stalled):
            result.setdefault(task, []).append(dict(reason='transport_failure' if failed else 'long_low_output_model_response',
                at=row.get('at'), seconds=seconds, completion_tokens=tokens,
                status=row.get('status'), error=row.get('error')))
    return result


def prepare():
    D.mkdir(exist_ok=True)
    if (D/'registration.json').exists():
        return
    source = D/'terminal_source'
    shutil.copytree(R/'artifacts/qwen35_paper_gaps_round579_20261112/terminal_source', source,
                    ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=True)
    registry = source/'scripts/shared_endpoint_actor_reservations.py'
    text = registry.read_text()
    text = text.replace("CAP_CONFIG=Path('/cpfs01/pnx/power_agent/artifacts/progress_confirmation_round375_20261025/supplement_priority_round381.json')",
                        "CAP_CONFIG=Path(os.environ.get('POWER_ACTOR_CAP_CONFIG', '/cpfs01/pnx/power_agent/artifacts/progress_confirmation_round375_20261025/supplement_priority_round381.json'))")
    registry.write_text(text)
    slots = source/'power_agent/native_request_slots_round348.py'
    text = slots.read_text().replace('import asyncio', 'import asyncio\nimport json\nimport os\nimport time\nfrom pathlib import Path')
    text = text.replace('    claim=None', '    claim=None\n    started=time.monotonic()')
    text = text.replace('        yield', "        log=os.environ.get('POWER_NATIVE_ADMISSION_LOG')\n        if log:\n            with Path(log).open('a') as stream:\n                stream.write(json.dumps(dict(at=time.time(), endpoint=endpoint, trial=trial, serial=serial, wait_seconds=time.monotonic()-started))+'\\n')\n        yield")
    slots.write_text(text)
    write(D/'actor_caps.json', dict(endpoint_caps={h.removeprefix('http://'):12 for h in HOSTS}))
    saved = read(R/'artifacts/benchmark_review_20261121/qwen35_results.json')
    write(D/'base_reference.json', dict(benchmarks={k:dict(mean=v['mean']['base'],
        complete_seeds=[r['seed'] for r in v['rows'] if len(r['arms'])==2 and all(a['n']==a['planned'] for a in r['arms'].values())],
        source_rows=v['rows']) for k,v in saved.items() if isinstance(v,dict) and 'mean' in v},
        policy='Frozen means of all saved complete historical paired Base cohorts. No new Base runs.'))
    jobs = []

    def add(original, domain, reasons, variant='fcd'):
        spec = read(original/'job.json')
        names = [t for t in spec['tasks'] if t in reasons]
        if not names:
            return
        name = f'{domain}_{variant}_s{spec["seed"]}_repair627'
        folder = D/'jobs'/name
        cloned = copy.deepcopy(spec)
        def relocate(v):
            if isinstance(v,str): return v.replace(str(original),str(folder))
            if isinstance(v,list): return [relocate(x) for x in v]
            if isinstance(v,dict): return {k:relocate(x) for k,x in v.items()}
            return v
        cloned = relocate(cloned)
        workers = 1 if domain=='claw' else 2
        cloned.update(id=name,folder=str(folder),tasks=names,seed_tasks=spec.get('seed_tasks',spec['tasks']),
            prior_sources=[],reused={},port=24000+len(jobs),concurrency=workers,
            live_trial_limit=workers,per_backend_live_trial_limit=workers,
            environment_preparation_limit=workers,attempt_limit=2,
            source_snapshot=str(source),runner_script='run_priority_job_round593.py',
            omni_api_base552='http://127.0.0.1:18912/v1',embedding_url='http://127.0.0.1:19851/v1')
        for key in ['task_endpoints','task_prerequisites588','unstarted_attempt_offsets','automation_delegation_round587','historical_reproduction599','admission_deadline_epoch579','skills_workers_by_phase562']:
            cloned.pop(key,None)
        write(folder/'job.json', cloned)
        write(folder/'selection.json',dict(original_folder=str(original),tasks={t:reasons[t] for t in names}))
        jobs.append(dict(id=name,folder=str(folder),original_folder=str(original),domain=domain,
            variant=variant,seed=spec['seed'],planned=len(names),workers=workers,benchmark=spec['benchmark']))

    for seed in [2029,2030,2031]:
        folder = P/f'seed_expansion_round621_20261117/jobs/tb_fcd_s{seed}_round621'
        add(folder,'tb',tb_faults(folder))
        folder = P/f'seed_expansion_round621_20261117/jobs/skills_fcd_s{seed}_round621'
        add(folder,'skills',gateway_faults(folder))
    # Finish missing tasks in the existing fixed cohort; retain its completed tasks.
    for row in read(P/'tb_claw_extension_round626_20261119/registration.json').get('jobs',[]):
        if row['variant']=='base':
            continue
        folder = Path(row['folder']);spec = read(folder/'job.json');scores = score_rows(spec)
        reasons = {t:dict(reason='unfinished_registered_method_task') for t in spec['tasks'] if t not in scores}
        if row['domain']=='claw':
            for t,evidence in gateway_faults(folder).items():
                if t in spec['tasks']: reasons[t]=evidence
        add(folder,row['domain'],reasons,row['variant'])
    write(D/'registration.json',dict(jobs=jobs))
    write(D/'protocol.json',dict(at=time.time(),model=MODEL,hosts=HOSTS,
        objective='Repair identified execution faults and complete existing method cohorts; reuse frozen historical Base means.',
        task_selection='TB pre-HTTP delay evidence; gateway transport errors or >=300s replies with <=2048 output tokens; missing registered method tasks. Selection does not use reward.',
        unchanged='Original FCD parameters, prompts, model weights/dtype, tools, evaluators and per-task budgets.',
        admission='One job per model host, two live TB/Skills tasks or one Claw scenario; twelve native request slots explicitly registered per host.',
        reporting='Preserve originals. Show all rerun outcomes and before/after merged full rosters, using the first valid repair outcome whether better or worse. Historical Base mean is unpaired; do not label it a fresh seed-paired control.',
        stopping='Run this finite registered repair list once. Retry unresolved infrastructure attempts only; never retry valid low scores to seek an improvement.'))


def environment():
    env={k:v for k,v in os.environ.items() if k.lower() not in ['http_proxy','https_proxy','all_proxy']}
    env.update(PYTHONPATH=str(R)+':/cpfs01/pnx/terminal-bench-2-1',
        POWER_ACTOR_CAP_CONFIG=str(D/'actor_caps.json'), POWER_NATIVE_ADMISSION_LOG=str(D/'native_admission.jsonl'),
        RESEARCH_BACKGROUND_JOB='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        TOKENIZERS_PARALLELISM='false',LITELLM_LOCAL_MODEL_COST_MAP='True',PYTHONUNBUFFERED='1')
    return env


def health(endpoint):
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(endpoint+'/get_server_info',timeout=3) as response:
            info=json.loads(response.read())
        return info.get('model_path')=='/cpfs01/models/'+MODEL and info.get('dtype')=='bfloat16'
    except Exception:
        return False


def report(jobs):
    rows=[]
    cohorts={}
    for job in jobs:
        spec=read(Path(job['folder'])/'job.json');new=score_rows(spec)
        oldspec=read(Path(job['original_folder'])/'job.json');old=score_rows(oldspec)
        merged=dict(old);merged.update(new)
        cohort=cohorts.setdefault(job['original_folder'],dict(original=old,repairs={},spec=oldspec,jobs=[]))
        cohort['repairs'].update(new);cohort['jobs'].append(job['id'])
        mean=lambda v:sum(x[0] for x in v.values())/sum(x[1] for x in v.values()) if v else None
        rows.append(dict(**job,completed=len(new),original_completed=len(old),full_planned=len(oldspec['tasks']),
            merged_completed=len(merged),original_mean=mean(old),merged_mean=mean(merged),
            repaired_tasks=[dict(task=t,before=old.get(t),after=v) for t,v in new.items()]))
    combined=[]
    for folder,value in cohorts.items():
        merged=dict(value['original']);merged.update(value['repairs'])
        combined.append(dict(original_folder=folder,seed=value['spec']['seed'],benchmark=value['spec']['benchmark'],
            full_planned=len(value['spec']['tasks']),completed=len(merged),repaired=len(value['repairs']),
            mean=sum(x[0] for x in merged.values())/sum(x[1] for x in merged.values()) if merged else None,
            repair_jobs=value['jobs']))
    write(D/'results.json',dict(at=time.time(),jobs=rows,combined_cohorts=combined,base_reference=str(D/'base_reference.json')))
    return rows


def run():
    prepare()
    jobs=read(D/'registration.json')['jobs'];active={};finished={}
    # Each new coordinator invocation resumes completed saved outputs, not live duplicate workers.
    import fcntl
    lock=(D/'coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        rows=report(jobs);counts={r['id']:r['completed'] for r in rows}
        for name,(process,host) in list(active.items()):
            if process.poll() is not None:
                finished[name]=dict(exit_code=process.returncode,host=host,at=time.time());del active[name]
        pending=[j for j in jobs if counts[j['id']]<j['planned'] and j['id'] not in finished and j['id'] not in active]
        occupied={h for _,h in active.values()}
        ready=[h for h in HOSTS if h not in occupied and health(h)]
        for host in ready:
            eligible=[j for j in pending if j['domain']!='claw' or (health_audio())]
            if not eligible:continue
            job=eligible[0];pending.remove(job);folder=Path(job['folder']);spec=read(folder/'job.json')
            spec.update(endpoint=host,endpoints=[host],endpoint_caps538={host:12})
            write(folder/'job.json',spec)
            with (folder/'dispatch.log').open('ab') as log:
                proc=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(folder/'supervisor.json'),'--',str(PY),str(R/'scripts/run_priority_job_round593.py'),'--job',str(folder/'job.json')],cwd=R,env=environment(),stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
            active[job['id']]=(proc,host)
        write(D/'status.json',dict(at=time.time(),manager_pid=os.getpid(),
            active={k:dict(supervisor_pid=v[0].pid,host=v[1]) for k,v in active.items()},
            jobs=[dict(id=j['id'],completed=counts[j['id']],planned=j['planned'],domain=j['domain']) for j in jobs],
            finished_workers=finished))
        if not active and all(counts[j['id']]>=j['planned'] or j['id'] in finished for j in jobs):
            write(D/'finished.json',dict(at=time.time(),complete=all(counts[j['id']]>=j['planned'] for j in jobs),workers=finished));return
        time.sleep(20)


def health_audio():
    try:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open('http://127.0.0.1:18912/health',timeout=2) as r:return r.status==200
    except Exception:return False


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    if args.prepare:prepare()
    else:run()
