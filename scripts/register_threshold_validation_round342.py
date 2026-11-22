"""Paired threshold sensitivity; reuse registered centers and retain every result."""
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
from scripts.calibrate_reasoning_boundaries_round341 import measure

GRIDS={'clawarena':[64,128,256,8192], 'skillsbench':[64,128,256,8192],
       'terminalbench':[256,512,1024,8192]}
CENTERS={'clawarena':128,'skillsbench':128,'terminalbench':512}
SOURCE=campaign.D/'terminal_source_round342'


def extend(plan,current):
    if 'threshold_validation_round342' in plan:return plan
    plan=json.loads(json.dumps(plan));old=list(plan['jobs']);added=[];cells=[]
    for seed in [111,222]:
        for benchmark,grid in GRIDS.items():
            for boundary in grid:
                policy=('method_explore_first' if boundary==CENTERS[benchmark]
                        else f'method_explore_first_b{boundary}')
                job=next((j for j in old if j['benchmark']==benchmark and j['seed']==seed and
                          j['policy']==policy),None)
                if job is None:
                    job=dict(id=f'{len(old)+len(added)+1:02d}_{benchmark}_{policy}_s{seed}',
                        benchmark=benchmark,policy=policy,seed=seed,scope='diagnostic',
                        tasks=list(plan['diagnostic_tasks'][benchmark]),phase='queued',
                        policy_overrides=dict(length_boundary=boundary),threshold_validation='round342')
                    if benchmark=='terminalbench':job['source_snapshot']=str(SOURCE)
                    added.append(job)
                cells.append(dict(benchmark=benchmark,seed=seed,boundary=boundary,policy=policy,
                    job=job['id'],center=boundary==CENTERS[benchmark],reused=job in old))
    # First seed screens every threshold on the same fixed subset; second seed
    # repeats the whole grid, rather than only reporting the observed winner.
    order=[]
    for seed in [111,222]:
        for benchmark in ['clawarena','terminalbench','skillsbench']:
            order += sorted((c for c in cells if c['benchmark']==benchmark and c['seed']==seed),
                            key=lambda c:(not c['center'],c['boundary']))
    all_jobs={j['id']:j for j in old+added}
    index=next(i for i,j in enumerate(old) if j['id']==current)
    prefix=old[:index+1];preserved={j['id'] for j in prefix}
    priority=[all_jobs[c['job']] for c in order if c['job'] not in preserved]
    selected=preserved|{j['id'] for j in priority}
    plan['jobs']=prefix+priority+[j for j in old+added if j['id'] not in selected]
    plan['policies']={k:vars(v) for k,v in POLICIES.items()}
    plan['threshold_validation_round342']=dict(at=campaign.now(),grids=GRIDS,centers=CENTERS,
        cells=cells,added_jobs=len(added),total_jobs=len(plan['jobs']),
        priority_after_current=[j['id'] for j in priority],current_job_preserved=current,
        design='Hold T, presence, top-p/top-k rules, prompts, workers, task budgets, fixed task subsets and seeds constant; vary only the length switch threshold.',
        seeds=[111,222],selection='Exploratory sensitivity. Report all settings, including losses; no winner-only replication.',
        metrics='Claw paper SMS and TCR; Skills official reward; Terminal success. Also realized long-branch rate, physical input/output/cached tokens and wall time.',
        caveat='Historical length exposure is descriptive, not a counterfactual score or proof of optimum.',
        missing='Keep valid zeros and first valid result; infrastructure unknown, not zero.',
        per_backend_concurrency=8)
    return plan


def exposure_report(profiles):
    result={}
    for benchmark,grid in GRIDS.items():
        p=profiles[benchmark];entries={}
        # Profiles store completed lengths >= threshold. The real branch can
        # be overridden by feedback; distinguish this potential exposure.
        for threshold in grid:
            exposure=p['exposure'].get(str(threshold))
            entries[str(threshold)]=exposure
        result[benchmark]=dict(completed_thoughts=p['completed_thoughts'],
            unclosed_thoughts=p['unclosed_thoughts'],potential_exposure=entries)
    return dict(benchmarks=result,note='Historical reasoning-length exceedance only; feedback overrides and changed policies alter actual branch exposure. No task-score claim.')


def main():
    path=campaign.D/'plan.json';before=json.loads(path.read_text())
    if 'threshold_validation_round342' in before:print('Already registered');return
    current=json.loads((campaign.D/'progress.json').read_text())['job'];plan=extend(before,current)
    profiles=measure()
    campaign.write(campaign.D/'analysis_round342/reasoning_profiles.json',profiles)
    campaign.write(campaign.D/'analysis_round342/historical_exposure.json',exposure_report(profiles))
    if not SOURCE.exists():shutil.copytree(campaign.D/'terminal_source_round341',SOURCE,
        ignore=shutil.ignore_patterns('__pycache__','*validation*.json'))
    shutil.copyfile(ROOT/'power_agent/research_sampling_round326.py',SOURCE/'power_agent/research_sampling_round326.py')
    templates=json.loads((SOURCE/'templates.json').read_text());known={j['id'] for j in before['jobs']}
    inputs=[build_config(templates[t],j,t,'http://127.0.0.1:18610/v1','threshold-check',campaign.D/'registration_check')
        for j in plan['jobs'] if j['id'] not in known and j['benchmark']=='terminalbench' for t in j['tasks']]
    campaign.write(SOURCE/'threshold_validation_inputs.json',inputs)
    code="import json;from pathlib import Path;from harbor.models.trial.config import TrialConfig;rows=json.loads(Path("+repr(str(SOURCE/'threshold_validation_inputs.json'))+").read_text());[TrialConfig.model_validate(r) for r in rows];print('Validated',len(rows),'threshold configurations')"
    subprocess.run([str(TB_PYTHON),'-c',code],cwd=ROOT,check=True)
    shutil.copyfile(path,campaign.D/'plan_before_round342.json');campaign.write(path,plan)
    for name in ['power_agent/research_sampling_round326.py','scripts/register_threshold_validation_round342.py',
                 'scripts/summarize_research_supplement_round326.py']:
        target=campaign.D/'source_round342'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    print(json.dumps(dict(added_jobs=len(plan['jobs'])-len(before['jobs']),jobs=len(plan['jobs']),
                         cells=len(plan['threshold_validation_round342']['cells'])),indent=2))


if __name__=='__main__':main()
