"""Complete the static-only replay over all 81 registered Skills tasks."""
import copy
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import rerun_skills_static_round462 as replay
from scripts.queue_skills_tuning_round416 import read, write
from scripts.report_skills_mainline_scale_round461 import task_scores

RUN = ROOT/'artifacts/skills_static_full_round463_20261101'
PILOT = replay.RUN
OLD = replay.OLD


def prepare():
    if (RUN/'registration.json').exists():
        return
    jobs = []
    for original in read(PILOT/'registration.json')['jobs']:
        tag, seed = original['tag'], original['seed']
        blocks = [read(OLD/'job_specs'/f'{tag}_skills_static458_{stage}.json')
                  for stage in ['confirmation', 'full']]
        tasks = [t for block in blocks for t in block['tasks']]
        assert len(tasks)==57 and not set(tasks)&set(original['tasks'])
        campaign = RUN/tag/f'seed{seed}'
        campaign.mkdir(parents=True, exist_ok=True)
        for name in ['gateway_source', 'terminal_source', 'assets', 'inventory.json',
                     'environment_overrides_round390', 'skills_template.json']:
            (campaign/name).symlink_to(Path(original['campaign'])/name)
        plan = read(Path(original['campaign'])/'plan.json')
        plan['tasks']['skillsbench'] = tasks
        write(campaign/'plan.json', plan)
        job = copy.deepcopy(original)
        job.update(id=f'{tag}_static_remaining57_s{seed}', campaign=str(campaign), tasks=tasks,
                   planned=57, port=36160+len(jobs),
                   folder=str(campaign/'jobs'/f'skillsbench_skills_static458_s{seed}'))
        job['spec'] = str(RUN/'job_specs'/(job['id']+'.json'))
        write(Path(job['spec']), job)
        jobs.append(job)
    write(RUN/'registration.json', dict(at=time.time(), jobs=jobs,
        planned_trajectories=228, combined_planned_trajectories=324,
        tasks_per_model_seed=81, earlier_24_task_run=str(PILOT),
        protocol='Unconditional static-only completion of all 81 registered tasks for each model and seed. '
                 'Retain the running 24-task replays, append the other disjoint 57 tasks. '
                 'Same frozen source and canonical native per-task seed mapping. '
                 'No base rerun, no promotion gate and no replacement of original results.'))


def report(jobs):
    earlier = read(PILOT/'registration.json')['jobs']
    results = []
    for job in jobs:
        pilot = next(j for j in earlier if j['tag']==job['tag'] and j['seed']==job['seed'])
        scores = dict(task_scores(pilot['folder']), **task_scores(job['folder']))
        row = dict(model=job['tag'], seed=job['seed'], completed=len(scores), planned=81,
                   mean_reward=sum(scores.values())/len(scores) if scores else None,
                   full_pass=sum(v==1 for v in scores.values()))
        if job['seed']==333:
            comparisons = []
            for policy in ['skills_static458', 'fixed_base']:
                old = {}
                for phase in ['pilot', 'confirmation', 'full']:
                    old.update(task_scores(OLD/job['tag']/policy/phase/'jobs'/f'skillsbench_{policy}_s333'))
                tasks = sorted(scores.keys() & old.keys())
                comparisons.append(dict(control=policy, n=len(tasks),
                    mean_delta=sum(scores[t]-old[t] for t in tasks)/len(tasks) if tasks else None))
            row['paired_existing'] = comparisons
        results.append(row)
    write(RUN/'summary.json', dict(at=time.time(), results=results,
        complete=all(r['completed']==81 for r in results)))


if __name__=='__main__':
    if '--prepare' in sys.argv:
        prepare()
    else:
        replay.RUN = RUN
        replay.report = report
        replay.main()
