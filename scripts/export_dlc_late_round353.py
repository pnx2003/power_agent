"""Reserve only the experiments behind the approximately40h priority prefix."""
import collections
import copy
import json
import math
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import run_research_supplement_round326 as campaign

EXPORT=campaign.D/'dlc_late_round353'


def completed_units(root,job):
    folder=root/'jobs'/job['id']
    if campaign.job_finished(folder,job):return len(job['tasks'])
    if job['benchmark']=='terminalbench':
        path=folder/'terminal_scores.json'
        scores=json.loads(path.read_text())['scores'] if path.exists() else {}
        return sum(t in scores and scores[t] in (0,1) for t in job['tasks'])
    if job['benchmark']=='skillsbench':
        path=folder/'manifest.json'
        rows=json.loads(path.read_text())['rows'] if path.exists() else []
        return len({r['task'] for r in rows if r.get('valid') and r['task'] in job['tasks']})
    path=folder/'report.json'
    return int(json.loads(path.read_text()).get('scenarios_count',0)) if path.exists() else 0


def estimate_hours(job,remaining):
    if remaining==0:return 0.
    if job['benchmark']=='terminalbench':return 1.+remaining/20
    if job['benchmark']=='clawarena':return .5+remaining*.25
    return 1.+remaining*(25.6/60)/8*1.2


def partition(before,root):
    local_ids=set(before['terminal_priority_round345']['priority'])|set(before['cross_benchmark_priority_round351']['promoted_jobs'])
    local=[];late=[]
    for job in before['jobs']:
        if job['id'] in local_ids or campaign.job_finished(root/'jobs'/job['id'],job):local.append(copy.deepcopy(job))
        else:late.append(copy.deepcopy(job))
    packs=[]
    for seed in sorted({j['seed'] for j in late}):
        cells=[]
        for job in late:
            if job['seed']!=seed:continue
            n=max(0,len(job['tasks'])-completed_units(root,job))
            cells.append(dict(job=job,remaining=n,estimated_hours=estimate_hours(job,n)))
        if not cells:continue
        count=max(1,math.ceil(sum(c['estimated_hours'] for c in cells)/24))
        bins=[dict(jobs=[],remaining_units=0,estimated_hours=0.) for _ in range(count)]
        for cell in sorted(cells,key=lambda c:-c['estimated_hours']):
            target=min(bins,key=lambda b:b['estimated_hours'])
            target['jobs'].append(cell['job']);target['remaining_units']+=cell['remaining'];target['estimated_hours']+=cell['estimated_hours']
        for index,b in enumerate(bins,1):
            # Keep Skills last so its prepared VMs are reused without waiting
            # through the other benchmarks' batches.
            b['jobs'].sort(key=lambda j:(['terminalbench','clawarena','skillsbench'].index(j['benchmark']),int(j['id'].split('_',1)[0])))
            packs.append(dict(pack_id=f'seed{seed}_part{index:02d}',benchmark='mixed',seed=seed,
                benchmark_counts=dict(collections.Counter(j['benchmark'] for j in b['jobs'])),
                campaign_root=str(root),model=before['model'],model_base='http://127.0.0.1:18600',
                expected_request_concurrency=8,target_hours=24,admission_hours=22,
                estimated_hours=round(b['estimated_hours'],1),remaining_units=b['remaining_units'],jobs=b['jobs']))
    plan=copy.deepcopy(before);plan['jobs']=local;plan['external_jobs']=late
    plan['dlc_late_offload_round353']=dict(at=campaign.now(),boundary='After the six full TerminalBench settings and twelve cross-benchmark priority settings; approximately40h, not a fixed start delay.',
        local_jobs=len(local),offloaded_jobs=len(late),pack_ids=[p['pack_id'] for p in packs],
        seed_policy='Retain seed111 only. No repeated seeds were reactivated.',
        estimates='Single-node rough budgeting: TB20 tasks/h plus1h per batch; Claw15min/scenario plus0.5h; Skills25.6min/task with8 workers,20% overhead plus1h. Real tail latency varies.',
        ownership='External jobs are removed from local admission. DLC uses the same original result directories and retains first valid scores including zero.',
        base_remains_paused=True)
    return plan,packs


def main():
    root=campaign.D;path=root/'plan.json';before=json.loads(path.read_text())
    if 'dlc_late_offload_round353' in before:
        print('DLC export already registered:',EXPORT);return
    plan,packs=partition(before,root);EXPORT.mkdir(parents=True,exist_ok=True)
    manifest_dir=EXPORT/'manifests';manifest_dir.mkdir(exist_ok=True)
    for pack in packs:campaign.write(manifest_dir/(pack['pack_id']+'.json'),pack)
    campaign.write(EXPORT/'index.json',dict(at=campaign.now(),packs=[{k:v for k,v in p.items() if k!='jobs'}|dict(job_ids=[j['id'] for j in p['jobs']]) for p in packs]))
    campaign.write(root/'plan_before_round353.json',before)
    campaign.write(path,plan)
    print(json.dumps(dict(registration=plan['dlc_late_offload_round353'],packs=[dict(id=p['pack_id'],jobs=len(p['jobs']),remaining=p['remaining_units'],estimated_hours=p['estimated_hours']) for p in packs]),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
