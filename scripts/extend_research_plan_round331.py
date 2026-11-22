"""Expand queued evidence without changing active jobs or selecting by outcomes."""
import copy
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from power_agent.research_sampling_round326 import POLICIES

D = ROOT / 'artifacts/research_supplement_round326_20261021'


def expand(plan):
    plan = copy.deepcopy(plan)
    if 'expansion_round331' in plan:
        return plan
    original = len(plan['jobs'])
    full = {b: next(j['tasks'] for j in plan['jobs'] if j['benchmark'] == b and j['scope'] == 'full')
            for b in ('clawarena', 'skillsbench')}
    for job in plan['jobs']:
        if job['policy'] == 'fixed_explore':
            job.update(scope='full', tasks=full[job['benchmark']])
    existing = {(j['benchmark'], j['policy'], j['seed']) for j in plan['jobs']}

    def add(benchmark, policy, seed, scope):
        if (benchmark, policy, seed) in existing:
            return
        plan['jobs'].append(dict(id=f"{len(plan['jobs'])+1:02d}_{benchmark}_{policy}_s{seed}",
            benchmark=benchmark, policy=policy, seed=seed, scope=scope,
            tasks=full[benchmark] if scope == 'full' else plan['diagnostic_tasks'][benchmark], phase='queued'))
        existing.add((benchmark, policy, seed))

    for seed in (111, 222, 333):
        for policy in ('fixed_base', 'method', 'fixed_general', 'fixed_explore'):
            for benchmark in ('clawarena', 'skillsbench'):
                add(benchmark, policy, seed, 'full')
    for policy in ('recovery_only', 'length_only', 'random_trigger', 'full_reply_recovery', 'temperature_only'):
        for benchmark in ('clawarena', 'skillsbench'):
            add(benchmark, policy, 222, 'diagnostic')
    for policy in ('method_boundary4096', 'method_boundary16384'):
        for benchmark in ('clawarena', 'skillsbench'):
            add(benchmark, policy, 111, 'diagnostic')
    # Keep the active first job stable; main results precede exploratory diagnostics.
    first, *rest = plan['jobs']
    rest.sort(key=lambda j: (j['scope'] != 'full', j['seed'], int(j['id'].split('_')[0])))
    plan['jobs'] = [first] + rest
    plan['policies'] = {k: vars(v) for k, v in POLICIES.items()}
    plan['seeds'] = [111, 222, 333]
    plan['expansion_round331'] = dict(at=datetime.now(timezone.utc).isoformat(), original_jobs=original,
        planned_jobs=len(plan['jobs']), added_jobs=len(plan['jobs'])-original,
        authorization='User requested trying the additional experiments toward a CCF A submission.',
        main='2 benchmarks × 4 policies × 3 seeds, full runnable task sets (24 jobs).',
        ablations='2 benchmarks × 5 ablations × 2 seeds, fixed diagnostic task sets (20 jobs).',
        sensitivity='2 benchmarks × 2 alternative boundaries × seed 111 (4 jobs); default 8192 reuses method.',
        ordering='Preserve active Base, then full main comparisons before diagnostics. IDs remain stable.',
        outcomes_used_for_selection=False,
        limitations=['Three seeds give limited seed uncertainty; report each seed and clustered intervals.',
                    'Random control matches historical trigger frequency in expectation, not exact realized compute.',
                    'Main Claw coverage is 19 runnable scenarios, not the complete benchmark.',
                    'No second model family available; cross-model evidence remains untested.'],
        reporting=['Official task reward/SMS and pass rate on identical completed tasks.',
                   'Paired task-cluster intervals and each replicate result; valid zero retained.',
                   'All physical calls, input/cached/output tokens and wall time; cost-quality frontier.',
                   'Error-trigger frequency, next-tool-cycle public error proxy and repeated tool calls.',
                   'Length-trigger frequency; sparse triggers cannot establish the length mechanism.',
                   'Report every fixed control and sensitivity setting; do not choose on test results.'])
    return plan


def main():
    path = D / 'plan.json'
    plan = json.loads(path.read_text())
    for j in plan['jobs']:
        if j['policy'] == 'fixed_explore' and j['scope'] == 'diagnostic':
            if (D / 'jobs' / j['id'] / 'job.json').exists():
                raise RuntimeError('Cannot expand an already started diagnostic job')
    result = expand(plan)
    if result == plan:
        print('Already expanded')
        return
    shutil.copyfile(path, D / 'plan_before_round331.json')
    temp = path.with_suffix('.round331.tmp')
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    temp.replace(path)
    for source in [ROOT/'power_agent/research_sampling_round326.py', Path(__file__),
                   ROOT/'scripts/summarize_research_supplement_round326.py']:
        target = D / 'source_round331' / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    print(json.dumps(dict(jobs=len(result['jobs']), queued=len(result['jobs'])-1,
        clawarena_scenarios=sum(len(j['tasks']) for j in result['jobs'] if j['benchmark']=='clawarena'),
        skillsbench_trials=sum(len(j['tasks']) for j in result['jobs'] if j['benchmark']=='skillsbench')), indent=2))


if __name__ == '__main__':
    main()
