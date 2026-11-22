"""Exploratory presence/filter interactions, with an earlier Claw diagnostic screen."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import run_research_supplement_round326 as campaign
from scripts.run_terminal_research_round335 import build_config,TB_PYTHON
from power_agent.research_sampling_round326 import POLICIES

SOURCE=campaign.D/'terminal_source_round339'
VARIANTS=['method_recovery_p025','method_recovery_p10','method_recovery_p15','method_presence_all05',
          'method_top_p09','method_top_p099','method_top_k40','method_combo_t12_p10']


def extend(plan,current_job):
    if 'parameter_sweep_round339' in plan:return plan
    plan=json.loads(json.dumps(plan))
    old_count=len(plan['jobs'])
    for seed in [111,222]:
        for policy in VARIANTS:
            for benchmark in ['clawarena','skillsbench','terminalbench']:
                j=dict(id=f"{len(plan['jobs'])+1:02d}_{benchmark}_{policy}_s{seed}",benchmark=benchmark,policy=policy,
                    seed=seed,scope='diagnostic',tasks=plan['diagnostic_tasks'][benchmark],phase='queued')
                if benchmark=='terminalbench':j['source_snapshot']=str(SOURCE)
                plan['jobs'].append(j)
    index=next(i for i,j in enumerate(plan['jobs']) if j['id']==current_job)
    prefix=plan['jobs'][:index+1]
    remaining=plan['jobs'][index+1:]
    # Finish the matching Skills method replication, then get the small Claw
    # temperature/presence screen before spending on further full sweeps.
    first=[j for j in remaining if j['id']=='04_skillsbench_method_s111']
    priority=[j for j in remaining if j['benchmark']=='clawarena' and j['seed']==111 and
              (j['policy'] in VARIANTS or j['policy'].startswith(('method_explore_t','method_short_t','method_action_t')))]
    selected={j['id'] for j in prefix+first+priority}
    plan['jobs']=prefix+first+priority+[j for j in plan['jobs'] if j['id'] not in selected]
    plan['policies']={k:vars(v) for k,v in POLICIES.items()}
    plan['parameter_sweep_round339']=dict(at=campaign.now(),added_jobs=len(plan['jobs'])-old_count,total_jobs=len(plan['jobs']),
        variants=VARIANTS,seeds=[111,222],task_selection='Existing fixed diagnostic subsets.',
        tuning_status='Exploratory tuning motivated by previous results; not independent confirmation of a selected winner.',
        changes='Recovery presence .25/1/1.5; presence .5 in all phases; filtered top-p .9/.99; filtered top-k 40; explore T1.2 with recovery presence 1.',
        no_automatic_winner_promotion=True,default_method_and_finished_results_preserved=True,
        current_job_preserved=current_job,priority_after_current=[j['id'] for j in first+priority],
        network='Unset http_proxy/https_proxy and case variants; external cache requests connect directly. Keep internal VM tunnels and caches.')
    return plan


def main():
    path=campaign.D/'plan.json';before=json.loads(path.read_text())
    if 'parameter_sweep_round339' in before:print('Already registered');return
    status=json.loads((campaign.D/'progress.json').read_text())
    if not status.get('job'):raise RuntimeError('Expected an active campaign job for preserving the queue prefix')
    plan=extend(before,status['job'])
    original=campaign.D/'terminal_source_round337'
    if not SOURCE.exists():shutil.copytree(original,SOURCE,ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['research_sampling_round326.py','code_recipe_sampling_round157.py','tb21_registered_sampling_round335.py']:
        shutil.copyfile(ROOT/'power_agent'/name,SOURCE/'power_agent'/name)
    templates=json.loads((SOURCE/'templates.json').read_text());inputs=[]
    existing={j['id'] for j in before['jobs']}
    for j in plan['jobs']:
        if j['id'] not in existing and j['benchmark']=='terminalbench':
            for task in j['tasks']:
                inputs.append(build_config(templates[task],j,task,'http://127.0.0.1:18610/v1','parameter-check',campaign.D/'registration_check'))
    campaign.write(SOURCE/'parameter_validation_inputs.json',inputs)
    code="import json;from harbor.models.trial.config import TrialConfig;from pathlib import Path;p=Path("+repr(str(SOURCE/'parameter_validation_inputs.json'))+");rows=json.loads(p.read_text());[TrialConfig.model_validate(r) for r in rows];print('Validated',len(rows),'parameter trial configurations')"
    subprocess.run([str(TB_PYTHON),'-c',code],cwd=ROOT,check=True)
    shutil.copyfile(path,campaign.D/'plan_before_round339.json');campaign.write(path,plan)
    for name in ['scripts/register_parameter_sweep_round339.py','power_agent/research_sampling_round326.py',
                 'power_agent/code_recipe_sampling_round157.py','power_agent/tb21_registered_sampling_round335.py',
                 'scripts/skillsbench_download_proxy_round320.py']:
        target=campaign.D/'source_round339'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    print(json.dumps(dict(jobs=len(plan['jobs']),added_jobs=48,added_task_runs=sum(len(j['tasks']) for j in plan['jobs'] if j['id'] not in existing),priority=plan['parameter_sweep_round339']['priority_after_current']),indent=2))


if __name__=='__main__':main()
