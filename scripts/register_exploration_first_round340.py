"""Prioritize trace-motivated dynamic tuning before the existing ablation queue."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from scripts import run_research_supplement_round326 as campaign
from scripts.run_terminal_research_round335 import build_config, TB_PYTHON
from power_agent.research_sampling_round326 import POLICIES

VARIANTS = ['method_explore_first', 'method_explore_cool_action', 'method_explore_mild']
SOURCE = campaign.D/'terminal_source_round340'


def extend(plan, current_job):
    if 'exploration_first_round340' in plan:
        return plan
    plan = json.loads(json.dumps(plan))
    original = list(plan['jobs'])
    added = []

    def add(benchmark, policy, seed, scope):
        tasks = (plan['diagnostic_tasks'][benchmark] if scope == 'diagnostic' else
                 next(j['tasks'] for j in original if j['benchmark'] == benchmark and j['scope'] == 'full'))
        job = dict(id=f'{len(original)+len(added)+1:02d}_{benchmark}_{policy}_s{seed}',
                   benchmark=benchmark, policy=policy, seed=seed, scope=scope,
                   tasks=list(tasks), phase='queued', tuning_revision='round340')
        if benchmark == 'terminalbench':
            job['source_snapshot'] = str(SOURCE)
        added.append(job)

    for seed in [111, 222]:
        for policy in VARIANTS:
            add('clawarena', policy, seed, 'diagnostic')
    # Evaluate all three predeclared candidates on a fresh seed. This is a
    # replication, not an untouched task holdout: these tasks have prior runs.
    for policy in VARIANTS:
        add('clawarena', policy, 333, 'full')
    for benchmark in ['skillsbench', 'terminalbench']:
        for policy in VARIANTS:
            add(benchmark, policy, 111, 'diagnostic')

    index = next(i for i, j in enumerate(original) if j['id'] == current_job)
    prefix = original[:index+1]
    remaining = original[index+1:]
    screens = added[:6]
    controls = [j for j in remaining if j['benchmark'] == 'clawarena' and
                j['policy'] in ('fixed_base', 'fixed_explore') and j['seed'] in (222, 333)]
    priority = screens[:3] + [j for j in controls if j['seed'] == 222] + screens[3:] + \
        [j for j in controls if j['seed'] == 333] + added[6:]
    selected = {j['id'] for j in priority}
    plan['jobs'] = prefix + priority + [j for j in remaining if j['id'] not in selected]
    plan['policies'] = {k: vars(v) for k, v in POLICIES.items()}
    plan['selection'] = ('Original confirmatory contrasts remain separate. Round340 is exploratory tuning '
                         'motivated by observed fixed-control results and public trajectory lengths; '
                         'report every candidate and fresh-seed replication, without guaranteed improvement.')
    plan['exploration_first_round340'] = dict(at=campaign.now(), variants=VARIANTS,
        added_jobs=len(added), total_jobs=len(plan['jobs']), current_job_preserved=current_job,
        priority_after_current=[j['id'] for j in priority],
        reason='917 manager replies: thought median 28, 0 length triggers at 8192, 184 feedback recoveries; action always returned to T0.6/presence0.',
        boundary_selection='128 tokens; 122/917 historical thoughts reached this length; chosen from lengths, not task rewards.',
        design='Exploratory Claw screen seeds111/222, all candidates full seed333, then Skills/TB diagnostic transfer; existing ablations deferred.',
        controls='Reuse completed matching-seed Base/fixed_explore; schedule missing seed222/333 controls before replication.',
        primary_metric='Paper SMS (round-weighted TCR times mean management); TCR, permissions and physical cost secondary.',
        reporting='All settings, valid zeros, infrastructure unknowns, and costs retained. Fresh seed is not untouched task holdout.',
        original_results_preserved=True, workers_unchanged=True, per_backend_concurrency=8)
    return plan


def main():
    path = campaign.D/'plan.json'
    before = json.loads(path.read_text())
    if 'exploration_first_round340' in before:
        print('Already registered')
        return
    current = json.loads((campaign.D/'progress.json').read_text())['job']
    plan = extend(before, current)
    if not SOURCE.exists():
        shutil.copytree(campaign.D/'terminal_source_round339', SOURCE,
                        ignore=shutil.ignore_patterns('__pycache__', '*validation*.json', '*inputs.json'))
    shutil.copyfile(ROOT/'power_agent/research_sampling_round326.py', SOURCE/'power_agent/research_sampling_round326.py')
    existing = {j['id'] for j in before['jobs']}
    templates = json.loads((SOURCE/'templates.json').read_text())
    inputs = [build_config(templates[t], j, t, 'http://127.0.0.1:18610/v1', 'explore-first-check',
                          campaign.D/'registration_check')
              for j in plan['jobs'] if j['id'] not in existing and j['benchmark'] == 'terminalbench'
              for t in j['tasks']]
    campaign.write(SOURCE/'exploration_first_validation.json', inputs)
    code = ("import json;from harbor.models.trial.config import TrialConfig;from pathlib import Path;"
            "rows=json.loads(Path("+repr(str(SOURCE/'exploration_first_validation.json'))+
            ").read_text());[TrialConfig.model_validate(r) for r in rows];print('Validated',len(rows),'configurations')")
    subprocess.run([str(TB_PYTHON), '-c', code], cwd=ROOT, check=True)
    shutil.copyfile(path, campaign.D/'plan_before_round340.json')
    campaign.write(path, plan)
    for name in ['power_agent/research_sampling_round326.py', 'scripts/register_exploration_first_round340.py']:
        target = campaign.D/'source_round340'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, target)
    print(json.dumps(plan['exploration_first_round340'], indent=2))


if __name__ == '__main__':
    main()
