"""Register bounded FCD parameter search and fixed-seed confirmation separately."""
import copy
import json
from pathlib import Path
import time

R = Path('/cpfs01/pnx/power_agent')
P = R / 'artifacts/qwen35_evidence_priority_round593_20261114'
D = P / 'fcd_refinement_round614'


def read(path):
    return json.loads(path.read_text())


def clone(source, name, seed, port, tasks=None, changes=None):
    source = Path(source)
    original = read(source / 'job.json')
    folder = D / 'jobs' / name
    def relocate(value):
        if isinstance(value, str):
            return value.replace(str(source), str(folder))
        if isinstance(value, list):
            return [relocate(v) for v in value]
        if isinstance(value, dict):
            return {k: relocate(v) for k, v in value.items()}
        return value
    job = relocate(copy.deepcopy(original))
    job.update(id=name, seed=seed, folder=str(folder), port=port,
               prior_sources=[], reused={}, concurrency=6,
               live_trial_limit=6, per_backend_live_trial_limit=6,
               environment_preparation_limit=4, priority=0)
    for key in ['unstarted_attempt_offsets', 'automation_delegation_round587', 'historical_reproduction599']:
        job.pop(key, None)
    if tasks is not None:
        job.update(tasks=tasks, seed_tasks=tasks)
    if changes:
        job.update(changes)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'job.json').write_text(json.dumps(job, indent=2))
    return dict(id=name, folder=str(folder), spec=str(folder / 'job.json'),
                benchmark=job['benchmark'], seed=seed, planned=len(job['tasks']), priority=0)


def prepare():
    D.mkdir(exist_ok=True)
    if (D / 'protocol.json').exists():
        return
    (D / 'pool').symlink_to(P / 'pool', target_is_directory=True)
    jobs = []
    # The already completed seed0 result is reused exactly once.
    old = P / 'paired_controls608/jobs/claw_window2_s0_round608'
    jobs.append(dict(id=old.name, folder=str(old), spec=str(old / 'job.json'),
                     benchmark='clawarena_audio', seed=0, planned=40, priority=0,
                     stage='claw_confirmation', variant='window2'))
    for index, seed in enumerate([111, 333]):
        source = P / f'claw_final_repeat596/jobs/claw_fcd_s{seed}_round596'
        profile = read(source / 'job.json')['progress_profile']
        profile['window'] = 2
        row = clone(source, f'claw_window2_s{seed}_round614', seed, 9700 + index,
                    changes=dict(progress_profile=profile))
        row.update(stage='claw_confirmation', variant='window2')
        jobs.append(row)

    development = {}
    variants = {
        'automation': {
            'mild_window1': dict(delta=.20, presence=.20, window=1,
                                 thought_presence_anchor=.15, search_streak=4),
            'precision_window1': dict(delta=.30, presence=.20, window=1,
                                      thought_presence_anchor=.15, typed_interface535=True),
        },
        'skills': {
            'mild_window1': dict(delta=.30, presence=.15, window=1,
                                 action_cooling=.10),
            'precision_window1': dict(delta=.30, presence=.30, window=1,
                                      action_cooling=.30, precision=.35),
        },
    }
    sources = {
        'automation': dict(fcd='jobs/auto_fcd_s222',
                           base='remaining_bench_controls609/jobs/auto_base_s222_round609'),
        'skills': dict(fcd='skills_seed111_full599/jobs/skills_fcd_s111_round599',
                       base='skills_seed111_full599/jobs/skills_base_s111_round599'),
    }
    for bench, count, seed, start_port in [('automation', 60, 111, 9710), ('skills', 12, 1717, 9720)]:
        template = read(P / sources[bench]['fcd'] / 'job.json')
        all_tasks = sorted(template['tasks'])
        tasks = [all_tasks[i * len(all_tasks) // count] for i in range(count)]
        development[bench] = dict(seed=seed, tasks=tasks,
                                  task_rule='Evenly spaced indices in sorted full task roster; no task score used.')
        for index, variant in enumerate(['base', 'current', *variants[bench]]):
            source = P / sources[bench]['base' if variant == 'base' else 'fcd']
            changes = dict(refinement_full_template=str(P / sources[bench]['fcd']))
            if variant in variants[bench]:
                key = 'automation468' if bench == 'automation' else 'skills509'
                config = copy.deepcopy(template[key])
                config.update(variants[bench][variant])
                changes[key] = config
            row = clone(source, f'{bench}_{variant}_dev_s{seed}_round614',
                        seed, start_port + index, tasks, changes)
            row.update(stage='development', variant=variant, domain=bench)
            jobs.append(row)
    protocol = dict(declared_at=time.time(), objective='Improve the fixed three-seed FCD mean over matched Base and the preselected low-seed ablations.',
                    original_results_retained=True, development=development,
                    confirmation_seeds=dict(automation=[222,333,444], skills=[0,111,333], claw=[0,111,333]),
                    variants=variants, jobs=jobs,
                    selection='For each development benchmark, choose the highest-scoring candidate only if the complete paired development mean strictly exceeds both current FCD and Base. Freeze that single configuration for all three full confirmation seeds.',
                    reuse='Claw window2 seed0 is previously observed development evidence, not independent confirmation; seed111/333 complete the fixed roster.',
                    ablations='Retain original low-seed ablation outcomes; label single-seed controls separately from three-seed averages. Do not select ablations by their result.',
                    budgets='Original prompts, model, per-task step/token budgets, tools, tests and scoring unchanged. Concurrency changes only.',
                    limits='Parameter search is development evidence. No guaranteed improvement, no best-seed or taskwise result selection. No TB retuning before its outstanding primary runs finish.')
    (D / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    (D / 'registration.json').write_text(json.dumps(dict(jobs=jobs), indent=2))


if __name__ == '__main__':
    prepare()
    print(D / 'protocol.json')
