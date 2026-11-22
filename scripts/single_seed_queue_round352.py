"""Pause seed replications and complete one fixed seed per benchmark setting."""
import copy
import json
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import run_research_supplement_round326 as campaign


def extend(before):
    if 'single_seed_round352' in before:return copy.deepcopy(before),[]
    plan=copy.deepcopy(before);deferred=[j for j in plan['jobs'] if j['seed']!=111]
    jobs=[j for j in plan['jobs'] if j['seed']==111];by_id={j['id']:j for j in jobs}
    expanded=[]
    # Reuse existing seed111 trials instead of starting a different-seed full run.
    for benchmark in ['clawarena','skillsbench']:
        full_tasks=next(j['tasks'] for j in before['jobs'] if j['benchmark']==benchmark and j['scope']=='full')
        for policy in ['method_explore_first','method_explore_cool_action','method_explore_mild']:
            job=next(j for j in jobs if j['benchmark']==benchmark and j['policy']==policy)
            old=list(job['tasks']);assert set(old)<=set(full_tasks)
            job['tasks']+=sorted(set(full_tasks)-set(old));job['scope']='full'
            job['full_extension_round352']=dict(original_tasks=old,seed=111,reuse_first_valid=True)
            expanded.append(job['id'])
    plan['jobs']=jobs;plan['seeds']=[111]
    plan['seed_note']='Single fixed seed111 per setting for exploratory effectiveness checks. Other seeds paused, all existing outcomes retained; no seed selected by reward.'
    priority=plan['terminal_priority_round345'];priority['priority']=[name for name in priority['priority'] if name in by_id]
    priority['seeds']=[111]
    plan['full_terminal_round350']['jobs']=list(priority['priority'])
    transfer=plan['cross_benchmark_priority_round351']
    transfer['after_terminal_jobs']=list(priority['priority'])
    transfer['promoted_jobs']=[name for name in transfer['promoted_jobs'] if name in by_id]
    transfer['seeds']=[111]
    transfer['design']='One fixed seed111 per setting. Expand existing seed111 trials to full scope for the three variants; preserve every first valid outcome. No seed replication or claim of multi-seed robustness.'
    transfer['order']='Complete six full TerminalBench settings, then twelve ClawArena-Team/SkillsBench settings, then remaining single-seed parameter screens and ablations.'
    transfer['added_jobs_deferred_round352']=list(transfer['added_jobs']);transfer['added_jobs']=[]
    assert len({(j['benchmark'],j['policy']) for j in jobs})==len(jobs)
    plan['single_seed_round352']=dict(at=campaign.now(),seed=111,original_jobs=len(before['jobs']),
        active_jobs=len(jobs),deferred_job_ids=[j['id'] for j in deferred],expanded_existing_jobs=expanded,
        terminal_priority_settings=len(priority['priority']),transfer_priority_settings=len(transfer['promoted_jobs']),
        rule='One fixed seed111 per benchmark/policy setting. Preserve all completed grades including zero. Cancel ungraded duplicate-seed trials and clean their environments; no infrastructure failure becomes zero.',
        base_remains_paused=True,first_valid_grades_preserved=True,per_backend_concurrency=8)
    return plan,deferred


if __name__=='__main__':
    r=campaign.D;path=r/'plan.json';before=json.loads(path.read_text());plan,deferred=extend(before)
    if not (r/'plan_before_round352.json').exists():campaign.write(r/'plan_before_round352.json',before)
    if deferred:campaign.write(r/'deferred_seed_replications_round352.json',dict(at=campaign.now(),jobs=deferred,outputs_retained=True))
    campaign.write(path,plan)
    print(json.dumps(plan['single_seed_round352'],ensure_ascii=False))
