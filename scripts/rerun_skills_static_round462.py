"""Independent static-only replay; retain previous results without replacement."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.queue_skills_tuning_round416 import read, write, environment
from scripts.report_skills_mainline_scale_round461 import task_scores
from scripts.process_admission_round457 import admission_allowed

RUN = ROOT/'artifacts/skills_static_replay_round462_20261101'
OLD = ROOT/'artifacts/paper_skills_round458_20261101'
SOURCE = ROOT/'artifacts/skills_mainline_scale_round461_20261101'
PY = ROOT/'artifacts/clawarena_team_env_round305/bin/python'


def prepare():
    if (RUN/'registration.json').exists():
        return
    jobs = []
    for tag in ['qwen35', 'qwen36']:
        source = RUN/tag/'source/gateway_source'
        shutil.copytree(SOURCE/tag/'source/gateway_source', source,
                        symlinks=True, ignore=shutil.ignore_patterns('__pycache__', '*.log'))
        original = read(OLD/'job_specs'/f'{tag}_skills_static458_pilot.json')
        for seed in [333, 777]:
            campaign = RUN/tag/f'seed{seed}'
            campaign.mkdir(parents=True, exist_ok=True)
            (campaign/'gateway_source').symlink_to(source)
            for name in ['terminal_source', 'assets', 'inventory.json',
                         'environment_overrides_round390', 'skills_template.json']:
                (campaign/name).symlink_to(Path(original['campaign'])/name)
            plan = read(Path(original['campaign'])/'plan.json')
            plan.update(default_seed=seed, automatic_replication=False)
            write(campaign/'plan.json', plan)
            job = dict(original, id=f'{tag}_static_replay_s{seed}', tag=tag,
                       seed=seed, campaign=str(campaign),
                       folder=str(campaign/'jobs'/f'skillsbench_skills_static458_s{seed}'),
                       endpoint='http://109.22.117.207:'+('31815' if tag=='qwen35' else '31817'),
                       host='154' if tag=='qwen35' else '141', port=36060+len(jobs))
            job['spec'] = str(RUN/'job_specs'/(job['id']+'.json'))
            write(Path(job['spec']), job)
            jobs.append(job)
    write(RUN/'registration.json', dict(at=time.time(), jobs=jobs,
        policy='skills_static458', planned_trajectories=96,
        protocol='Static only, both models, original 24 tasks in original order. '
                 'Fresh seed333 replay and seed777 replication in separate clean run directories. '
                 'No old trajectory reuse, no base rerun, no best-of selection. '
                 'First valid reward including zero retained; infrastructure failures only may retry. '
                 'Compare seed333 replay with original static and existing base on identical completed tasks; '
                 'seed777 only measures static replication, not a same-seed comparison with old base. '
                 'Prompts, tools, official task budgets, task images and evaluator unchanged. '
                 'Shared six-request Skills lanes retained; supervisor reaps descendants.',
        parameters=dict(thought_temperature=.6, action_temperature=.4,
                        presence_penalty=0., repetition_penalty=1., top_p=.95, top_k=20)))


def report(jobs):
    results = []
    for j in jobs:
        scores = task_scores(j['folder'])
        row = dict(id=j['id'], seed=j['seed'], model=j['tag'], completed=len(scores),
                   planned=j['planned'], mean_reward=sum(scores.values())/len(scores) if scores else None,
                   passed=sum(v==1 for v in scores.values()))
        if j['seed']==333:
            comparisons = []
            for policy in ['skills_static458', 'fixed_base']:
                old = task_scores(OLD/j['tag']/policy/'pilot/jobs'/f'skillsbench_{policy}_s333')
                tasks = sorted(scores.keys() & old.keys())
                comparisons.append(dict(control=policy, n=len(tasks), tasks=tasks,
                    mean_delta=sum(scores[t]-old[t] for t in tasks)/len(tasks) if tasks else None))
            row['paired_existing'] = comparisons
        results.append(row)
    write(RUN/'summary.json', dict(at=time.time(), results=results,
        complete=all(r['completed']==r['planned'] for r in results)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--prepare', action='store_true')
    args = p.parse_args()
    if args.prepare:
        prepare()
        return
    jobs = read(RUN/'registration.json')['jobs']
    with (RUN/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active, starts, exits = {}, {}, {}
        while True:
            for name, (child, job) in list(active.items()):
                if child.poll() is not None:
                    exits[name] = dict(code=child.returncode, at=time.time())
                    del active[name]
            report(jobs)
            for job in jobs:
                name = job['id']
                if (RUN/'cancelled_by_user_round469.json').exists() or name in active or len(task_scores(job['folder']))>=job['planned']:
                    continue
                if any(j['tag']==job['tag'] for _, j in active.values()):
                    continue
                if starts.get(name, 0)>=3 or not admission_allowed():
                    continue
                if name in exits and time.time()-exits[name]['at']<180:
                    continue
                with (RUN/(name+'.log')).open('a') as log:
                    child = subprocess.Popen([str(PY), '-u', str(ROOT/'scripts/run_skills_mainline_scale_round461.py'),
                        '--job', job['spec']], cwd=ROOT, env=environment(), stdin=subprocess.DEVNULL,
                        stdout=log, stderr=log, start_new_session=True)
                active[name] = child, job
                starts[name] = starts.get(name, 0)+1
            write(RUN/'status.json', dict(at=time.time(), host=socket.gethostname(),
                active={n:c.pid for n,(c,_) in active.items()}, starts=starts, exits=exits))
            if not active and all(len(task_scores(j['folder']))>=j['planned'] or starts.get(j['id'],0)>=3 for j in jobs):
                break
            time.sleep(20)


if __name__=='__main__':
    main()
