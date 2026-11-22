"""Fixed development/confirmation split, then full evaluation of one frozen recipe."""
import fcntl
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

R = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(R))
from scripts.assess_automation_tuning_round493 import outcomes

D = R/'artifacts/qwen36_automation_tuning_round567_20261110'
PY = R/'artifacts/clawarena_team_env_round305/bin/python'

def read(p):
    return json.loads(p.read_text()) if p.exists() else {}

def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix('.tmp567')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(p)

def prepare():
    if (D/'registration.json').exists():
        return read(D/'registration.json')
    old = R/'artifacts/exploration_window_round509_20261103/jobs/qwen36_automationbench_main_full_s111'
    template = read(old/'job.json')
    canonical = template['seed_tasks']
    phases = {name: [] for name in ('pilot', 'confirmation', 'remaining')}
    for domain in sorted({t.split('.')[0] for t in canonical}):
        names = sorted(t for t in canonical if t.startswith(domain+'.'))
        random.Random(567).shuffle(names)
        for phase, lo, hi in [('pilot',0,6), ('confirmation',6,12), ('remaining',12,100)]:
            phases[phase].extend(names[lo:hi])
    assert len(set(sum(phases.values(), []))) == 600
    base = template['automation468']
    recipes = {
        'original': base,
        'precision_mild': dict(base, precision=.4, window=1, delta=.3, presence=.25),
        'thought_diversity': dict(base, precision=.4, thought_presence_anchor=.3, presence=.5),
        'phase_anchor': dict(base, precision=.4, thought_anchor=.8, action_anchor=.6,
                             thought_presence_anchor=.3, delta=.25, presence=.5),
    }
    jobs = []
    for variant, config in recipes.items():
        for phase, tasks in phases.items():
            if variant == 'original' and phase == 'remaining':
                continue
            folder = D/'jobs'/variant/phase
            folder.mkdir(parents=True, exist_ok=True)
            job = dict(template, id='qwen36_auto567_'+variant+'_'+phase, folder=str(folder),
                       tasks=tasks, port=46700+len(jobs), concurrency=1,
                       endpoints=['http://109.22.128.141:8000'], endpoint='http://109.22.128.141:8000',
                       slot_directory=str(R/'artifacts/qwen36_remote_skills_round559_20261110/request_slots'),
                       automation_slots567=str(D/'request_slots'), calibration509=True,
                       automation468=config, prior_sources=[], reused={}, tuning567=True)
            write(folder/'job.json', job)
            jobs.append(dict(variant=variant, phase=phase, folder=str(folder), spec=str(folder/'job.json')))
    reg = dict(at=time.time(), model=template['model'], seed=111, phases=phases,
               recipes=recipes, jobs=jobs, deadline=time.time()+24*3600,
               protocol='Fixed domain-stratified 36 development / 36 confirmation / 528 remaining. '
               'Reuse first-valid 600 Base and original FCD outcomes. Reevaluate original controller '
               'on development and confirmation using the same endpoint as candidates. '
               'Select one fixed recipe on development reward, independently confirm above Base, '
               'historical FCD and fresh original controller before full remaining evaluation. '
               'Preserve all valid zeros; no per-task recipe selection. Same official API toolset, '
               'prompts, max50 steps, model/token budgets and seed mapping as existing full runs. '
               'At most two concurrent Automation model requests inside the shared Skills cap. '
               'No automatic paper replacement.')
    write(D/'registration.json', reg)
    return reg

def controls():
    result = {'Base': {}, 'FCD': {}}
    for line in (R/'paper/feedback_conditioned_sampling/data/task_results.jsonl').open():
        x = json.loads(line)
        if x['model']=='qwen36' and x['benchmark']=='AutomationBench' and x['method'] in result:
            result[x['method']][x['task']] = dict(score=float(x['score']))
    return result

def compare(values, control, tasks):
    names = set(values)&set(control)&set(tasks)
    return dict(n=len(names), planned=len(tasks), complete=len(names)==len(tasks),
                candidate_mean=sum(values[t]['score'] for t in names)/len(names) if names else None,
                control_mean=sum(control[t]['score'] for t in names)/len(names) if names else None,
                delta=sum(values[t]['score']-control[t]['score'] for t in names)/len(names) if names else None)

def main():
    D.mkdir(parents=True, exist_ok=True)
    with (D/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reg = prepare()
        children = {}
        admitted = set()
        env = {k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
        env.update(PYTHONPATH=str(R), PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', AGENTBAY_LOG_LEVEL='CRITICAL')
        def launch(job):
            key = (job['variant'],job['phase'])
            if key in admitted:
                return
            folder = Path(job['folder'])
            with (folder/'runner.log').open('ab') as log:
                children[key] = subprocess.Popen([str(PY), str(R/'scripts/process_supervisor_round457.py'),
                    '--state', str(folder/'supervisor.json'), '--', str(PY),
                    str(R/'scripts/run_automation_round567.py'), '--job', job['spec']],
                    cwd=R, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
            admitted.add(key)
        def job(variant, phase):
            return next(j for j in reg['jobs'] if j['variant']==variant and j['phase']==phase)
        winner = read(D/'status.json').get('winner')
        import urllib.request
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        endpoint = read(Path(reg['jobs'][0]['spec']))['endpoints'][0]
        while True:
            try:
                with opener.open(endpoint+'/get_model_info', timeout=4) as response:
                    model = json.load(response)
                assert 'Qwen3.6-35B-A3B' in model['model_path']
                with opener.open(endpoint+'/health', timeout=4) as response:
                    assert response.status == 200
                break
            except (OSError, ValueError, AssertionError):
                write(D/'status.json',dict(at=time.time(),stage='waiting_for_model_service',
                    endpoint=endpoint,winner=winner,active={}))
                time.sleep(10)
        phase = 'pilot'
        for variant in reg['recipes']:
            launch(job(variant, 'pilot'))
        fixed = controls()
        while True:
            values = {(j['variant'],j['phase']):outcomes(Path(j['folder'])) for j in reg['jobs']}
            rows = []
            for j in reg['jobs']:
                key = (j['variant'],j['phase'])
                control = dict(fixed, fresh_original=values.get(('original',j['phase']), {}))
                rows.append(dict(variant=j['variant'], phase=j['phase'], completed=len(values[key]),
                    planned=len(reg['phases'][j['phase']]),
                    comparisons={name:compare(values[key],v,reg['phases'][j['phase']]) for name,v in control.items()},
                    process_exit=children[key].poll() if key in children else None))
            stage = phase+'_running'
            current = [x for x in rows if x['phase']==phase and (phase=='pilot' or x['variant'] in ('original',winner))]
            complete = all(x['completed']==x['planned'] for x in current)
            if complete:
                if phase=='pilot':
                    winner = max((x for x in current if x['variant']!='original'),
                                 key=lambda x:x['comparisons']['Base']['candidate_mean'])['variant']
                    phase='confirmation'
                    for variant in ('original',winner):
                        launch(job(variant,phase))
                    stage='confirmation_running'
                elif phase=='confirmation':
                    selected = next(x for x in current if x['variant']==winner)
                    if all(c['complete'] and c['delta']>0 for c in selected['comparisons'].values()):
                        phase='remaining'
                        launch(job(winner,phase))
                        stage='full_remaining_running'
                    else:
                        stage='confirmation_not_improved'
                else:
                    stage='full_complete'
            active = {v+':'+p:c.pid for (v,p),c in children.items() if c.poll() is None}
            if not active and not complete:
                stage='needs_attention'
            combined = {}
            if winner:
                for part in reg['phases']:
                    for task,value in values.get((winner,part),{}).items():
                        combined.setdefault(task,value)
            write(D/'status.json',dict(at=time.time(),stage=stage,winner=winner,active=active,jobs=rows,
                selected_full_roster=dict(completed=len(combined),planned=600,
                    mean_reward=sum(v['score'] for v in combined.values())/len(combined) if combined else None,
                    passed=sum(v['score']==1 for v in combined.values())),
                skills_jobs_stopped=False))
            if stage in ('confirmation_not_improved','full_complete','needs_attention'):
                break
            if time.time()>reg['deadline']:
                write(D/'admission_closed.json',dict(at=time.time(),reason='24h window elapsed; admitted tasks drain'))
                for child in children.values():
                    child.wait()
                break
            time.sleep(20)
        for child in children.values():
            child.wait()

if __name__=='__main__':
    main()
