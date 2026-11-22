"""Honor missing-only Base admission and preserve historical comparison provenance."""
import copy
import json
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import run_research_supplement_round326 as campaign


def defer_queued(manifest,missing):
    deferred=[]
    for row in manifest['rows']:
        if row['phase']=='queued' and row['task'] not in missing:
            row.update(phase='deferred',admission_deferred_round343=True,
                       admission_reason='Historical Base already valid; prioritize dynamic validation.')
            deferred.append(row['task'])
    manifest['base_admission_round343']=dict(missing_only=sorted(missing),
        allow_running_to_finish=True,keep_all_valid_results=True)
    return deferred


def amend(plan,current,finished):
    plan=copy.deepcopy(plan);jobs=plan['jobs']
    deferred=[j for j in jobs if j['policy']=='fixed_base' and j['id'] not in finished]
    removed={j['id'] for j in deferred}
    index=next(i for i,j in enumerate(jobs) if j['id']==current)
    prefix=jobs[:index]
    # The live Python for-loop already consumed the current slot. Fill that
    # slot with a completed job so its next index starts the priority work.
    replacement=next(j for j in jobs[index+1:] if j['id'] in finished)
    chosen={j['id'] for j in prefix}|{replacement['id']}
    plan['jobs']=prefix+[replacement]+[j for j in jobs if j['id'] not in removed|chosen]
    plan['base_reuse_round343']=dict(at=campaign.now(),
        instruction='Reuse completed Base; only missing tasks may be admitted. Dynamic methods and thresholds first.',
        removed_from_active_queue=[j['id'] for j in deferred],
        running_base=current,drain_running_tasks=True,replacement_completed_job=replacement['id'],
        replication_note='Deferred fresh-seed Base runs are not completed replications. Historical results retain their original seeds, sampler and harness provenance.',
        terminalbench_note='Historical native_stats uses different sampling from registered fixed_base; do not relabel it as an identical-settings paired control.')
    return plan,deferred


def main():
    r=campaign.D;path=r/'plan.json';before=json.loads(path.read_text())
    if 'base_reuse_round343' in before:print('Already applied');return
    status=json.loads((r/'progress.json').read_text());current=status['job']
    finished={j['id'] for j in before['jobs'] if (r/'jobs'/j['id']/'terminal.json').exists()
              and json.loads((r/'jobs'/j['id']/'terminal.json').read_text())['phase']=='finished'}
    plan,deferred=amend(before,current,finished)
    historical=campaign.SKILLS/'manifest.json'
    rows=json.loads(historical.read_text())['rows']
    valid={x['task'] for x in rows if x['arm']=='base' and x.get('valid')}
    active=next(j for j in before['jobs'] if j['id']==current)
    missing=sorted(set(active['tasks'])-valid)
    audit=r/'analysis_round343';audit.mkdir(exist_ok=True)
    campaign.write(audit/'deferred_base_jobs.json',dict(jobs=deferred,historical_skills_manifest=str(historical),
        historical_valid=len(valid),covered_current_tasks=len(set(active['tasks'])&valid),missing_tasks=missing,
        instruction='Preserve completed outcomes, keep active attempts, admit only these genuinely missing tasks.',
        current_job=current,current_controller_pid=status['child_pid']))
    shutil_path=r/'plan_before_round343.json';campaign.write(shutil_path,before);campaign.write(path,plan)
    print(json.dumps(dict(active_jobs=len(plan['jobs']),deferred_jobs=len(deferred),missing_tasks=missing,
                         current_worker_controller=status['child_pid']),indent=2))


if __name__=='__main__':main()
