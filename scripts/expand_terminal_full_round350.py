"""Extend the existing registered tuning jobs, preserving task order and grades."""
import copy
import json
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import run_research_supplement_round326 as campaign


def extend(plan,tasks):
    result=copy.deepcopy(plan)
    priority=set(result['terminal_priority_round345']['priority'])
    assert len(tasks)==len(set(tasks))==89
    changed=[]
    for job in result['jobs']:
        if job['id'] not in priority:continue
        assert job['benchmark']=='terminalbench' and job['policy'].startswith('method')
        assert set(job['tasks'])<=set(tasks)
        old=list(job['tasks'])
        job['tasks']+=sorted(set(tasks)-set(old))
        job['scope']='full'
        job.setdefault('full_extension_round350',dict(original_tasks=old,reuse_first_valid=True))
        job.update(source_snapshot=str(campaign.D/'terminal_source_round348'),
            native_request_slot_admission=True,live_trial_limit=16)
        changed.append(job['id'])
    result.setdefault('full_terminal_round350',dict(at=campaign.now(),jobs=changed,tasks_per_job=89,
        base_rerun=False,first_valid_zero_preserved=True,physical_requests_per_endpoint=8,
        comparisons='Task intersections; historical Base and same-seed candidate comparisons reported separately.'))
    return result


if __name__=='__main__':
    path=campaign.D/'plan.json';plan=json.loads(path.read_text())
    tasks=list(json.loads((campaign.D/'terminal_source_round348/templates.json').read_text()))
    expanded=extend(plan,tasks)
    if not (campaign.D/'plan_before_round350.json').exists():
        campaign.write(campaign.D/'plan_before_round350.json',plan)
    campaign.write(path,expanded)
    print(json.dumps(expanded['full_terminal_round350']))
