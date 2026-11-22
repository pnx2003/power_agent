"""Pre-register one-factor-at-a-time temperature sensitivity on fixed task subsets."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import run_research_supplement_round326 as campaign
from scripts.run_terminal_research_round335 import SOURCE as ORIGINAL_SOURCE,build_config,TB_PYTHON
from power_agent.research_sampling_round326 import POLICIES

VARIANTS=['method_explore_t08','method_explore_t12','method_short_t04','method_short_t08','method_action_t04','method_action_t08']
SOURCE=campaign.D/'terminal_source_round337'


def extend(plan):
    if 'temperature_sweep_round337' in plan:return plan
    plan=json.loads(json.dumps(plan))
    for seed in [111,222]:
        for policy in VARIANTS:
            for benchmark in ['clawarena','skillsbench','terminalbench']:
                job=dict(id=f"{len(plan['jobs'])+1:02d}_{benchmark}_{policy}_s{seed}",benchmark=benchmark,
                    policy=policy,seed=seed,scope='diagnostic',tasks=plan['diagnostic_tasks'][benchmark],phase='queued')
                if benchmark=='terminalbench':job['source_snapshot']=str(SOURCE)
                plan['jobs'].append(job)
    plan['policies']={name:vars(policy) for name,policy in POLICIES.items()}
    plan['temperature_sweep_round337']=dict(at=campaign.now(),added_jobs=36,total_jobs=len(plan['jobs']),
        reference=dict(short_temperature=.6,explore_temperature=1.,action_temperature=.6),
        grid=dict(explore_temperature=[.8,1.2],short_temperature=[.4,.8],action_temperature=[.4,.8]),
        design='Change exactly one phase temperature at a time; original method is the shared reference.',
        fixed='Keep top-p/top-k, presence penalty, length boundary, prompts, tools and task budgets unchanged.',
        seeds=[111,222],task_selection='Reuse registered diagnostic subsets; no task outcome used to choose the temperature grid.',
        reporting='Report all settings as exploratory sensitivity, including losses. Do not label the best test result as an independently confirmed tuned method.',
        baseline_reuse='Reuse the matching-seed default-method tasks from full runs; do not rerun completed Base.',
        terminal_source=str(SOURCE),original_terminal_source_preserved=str(ORIGINAL_SOURCE),
        admission='Append to existing campaign; one controller, 8 active requests/actors per endpoint.')
    return plan


def main():
    path=campaign.D/'plan.json';before=json.loads(path.read_text())
    if 'temperature_sweep_round337' in before:
        print('Already registered');return
    plan=extend(before)
    if not SOURCE.exists():shutil.copytree(ORIGINAL_SOURCE,SOURCE,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(ROOT/'power_agent/research_sampling_round326.py',SOURCE/'power_agent/research_sampling_round326.py')
    templates=json.loads((SOURCE/'templates.json').read_text())
    inputs=[]
    for job in plan['jobs'][len(before['jobs']):]:
        if job['benchmark']=='terminalbench':
            for task in job['tasks']:
                inputs.append(build_config(templates[task],job,task,'http://127.0.0.1:18610/v1','temperature-check',campaign.D/'registration_check'))
    campaign.write(SOURCE/'temperature_config_validation.json',inputs)
    code="import json;from harbor.models.trial.config import TrialConfig;from pathlib import Path;p=Path("+repr(str(SOURCE/'temperature_config_validation.json'))+");rows=json.loads(p.read_text());[TrialConfig.model_validate(r) for r in rows];print('Validated',len(rows),'temperature trial configurations')"
    subprocess.run([str(TB_PYTHON),'-c',code],cwd=ROOT,check=True)
    shutil.copyfile(path,campaign.D/'plan_before_round337.json')
    campaign.write(path,plan)
    for source in ['power_agent/research_sampling_round326.py','scripts/register_temperature_sweep_round337.py','scripts/run_terminal_research_round335.py']:
        dest=campaign.D/'source_round337'/source;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/source,dest)
    print(json.dumps(dict(added_jobs=36,total_jobs=len(plan['jobs']),added_task_runs=sum(len(j['tasks']) for j in plan['jobs'][len(before['jobs']):]),terminal_configurations=len(inputs)),indent=2))


if __name__=='__main__':main()
