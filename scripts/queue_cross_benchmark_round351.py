"""Move corrected transfer experiments ahead of the broad parameter sweep."""
import copy
import json
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import run_research_supplement_round326 as campaign

VARIANTS=['method_explore_first','method_explore_cool_action','method_explore_mild']


def extend(before):
    if 'cross_benchmark_priority_round351' in before:return copy.deepcopy(before)
    plan=copy.deepcopy(before);jobs=plan['jobs'];known={j['id'] for j in jobs}
    restored=copy.deepcopy(plan['terminal_priority_round345']['deferred_claw_job'])
    assert restored['policy'].startswith('method')
    if restored['id'] not in known:jobs.append(restored)
    full_tasks=list(next(j['tasks'] for j in jobs if j['benchmark']=='skillsbench' and j['scope']=='full'))
    added=[];ordinal=max(int(j['id'].split('_',1)[0]) for j in jobs)+1
    for policy in VARIANTS:
        assert not any(j['benchmark']=='skillsbench' and j['policy']==policy and j['seed']==333 for j in jobs)
        job=dict(id=f'{ordinal}_skillsbench_{policy}_s333',benchmark='skillsbench',policy=policy,
            seed=333,scope='full',tasks=list(full_tasks),phase='queued',policy_overrides={'length_boundary':128},
            reasoning_calibration='round341',cross_benchmark_validation='round351')
        jobs.append(job);added.append(job['id']);ordinal+=1
    promoted=[]
    for seed in [111,222]:
        for policy in VARIANTS+['method_explore_first_b64','method_explore_first_b256','method_explore_first_b8192']:
            for benchmark in ['clawarena','skillsbench']:
                promoted.extend(j for j in jobs if j['benchmark']==benchmark and j['policy']==policy and
                    j['seed']==seed and j['scope']=='diagnostic')
    for policy in VARIANTS:
        for benchmark in ['clawarena','skillsbench']:
            promoted.extend(j for j in jobs if j['benchmark']==benchmark and j['policy']==policy and
                j['seed']==333 and j['scope']=='full')
    priority=plan['terminal_priority_round345']['priority'];by_id={j['id']:j for j in jobs}
    first=min(i for i,j in enumerate(jobs) if j['id'] in priority)
    prefix=jobs[:first];selected={j['id'] for j in prefix+promoted}|set(priority)
    plan['jobs']=prefix+[by_id[name] for name in priority]+promoted+[j for j in jobs if j['id'] not in selected]
    assert len(plan['jobs'])==len({j['id'] for j in plan['jobs']})
    plan['cross_benchmark_priority_round351']=dict(at=campaign.now(),
        after_terminal_jobs=priority,promoted_jobs=[j['id'] for j in promoted],
        added_jobs=added,restored_claw_job=restored['id'],
        skills_full_tasks=len(full_tasks),claw_full_scenarios=19,seeds=[111,222,333],
        design='Run existing fixed diagnostic screens at seeds111/222, then every predeclared variant at full scope seed333. Seed333 is a replication, not an untouched task holdout.',
        order='Finish all ten full TerminalBench candidates, then alternate ClawArena-Team and SkillsBench transfer studies, then the existing broader grid and ablations.',
        base_remains_paused=True,completed_results_preserved=True,per_backend_concurrency=8,
        datasets='Reuse local cached tasks and corrected harnesses; remote model connections bypass environment proxies.')
    return plan


def inventory(plan,root,active):
    rows=[]
    for j in plan['jobs']:
        folder=root/'jobs'/j['id'];done=campaign.job_finished(folder,j)
        rows.append(dict(id=j['id'],benchmark=j['benchmark'],policy=j['policy'],seed=j['seed'],
            planned_units=len(j['tasks']),phase='finished' if done else 'running' if j['id'] in active else 'queued'))
    counts={benchmark:{phase:sum(j['benchmark']==benchmark and j['phase']==phase for j in rows)
        for phase in ['finished','running','queued']} for benchmark in ['terminalbench','clawarena','skillsbench']}
    result=dict(at=campaign.now(),counts=counts,total=len(rows),jobs=rows,
        batch_definition='One policy, seed and task scope; a batch is not an individual task.')
    campaign.write(root/'queue_inventory_round351.json',result)
    return result


if __name__=='__main__':
    r=campaign.D;path=r/'plan.json';before=json.loads(path.read_text());plan=extend(before)
    templates={row['task'] for row in json.loads((r/'skills_template.json').read_text())}
    for name in plan['cross_benchmark_priority_round351']['added_jobs']:
        job=next(j for j in plan['jobs'] if j['id']==name)
        assert set(job['tasks'])<=templates
        from power_agent.research_sampling_round326 import policy_for
        policy_for(job['policy'],job['policy_overrides'])
    if not (r/'plan_before_round351.json').exists():campaign.write(r/'plan_before_round351.json',before)
    campaign.write(path,plan)
    restored=r/'jobs'/plan['cross_benchmark_priority_round351']['restored_claw_job']/'terminal.json'
    if restored.exists() and json.loads(restored.read_text())['phase']=='paused':
        restored.rename(restored.with_name('terminal_before_resume_round351.json'))
    active=json.loads((r/'rolling_terminal_state_round347.json').read_text())['active_batch_ids']
    result=inventory(plan,r,active)
    print(json.dumps(dict(registration=plan['cross_benchmark_priority_round351'],counts=result['counts'],total=result['total']),ensure_ascii=False))
