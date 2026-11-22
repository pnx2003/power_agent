"""Run the time-zone-corrected outage supplement after the first repair cohort."""
import json
import os
from pathlib import Path
import subprocess
import statistics
import sys
import signal
import time

R=Path('/cpfs01/pnx/power_agent')
D=R/'artifacts/method_recovery_round627_20261121'
sys.path.insert(0,str(R))


def live(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except FileNotFoundError:return False


def summarize():
    from scripts.audit_seed_triplets_round621 import inventory
    from scripts.analyze_evidence_round593 import score_rows,read
    groups=inventory();overrides={}
    for job in read(D/'registration.json')['jobs']:
        values=score_rows(read(Path(job['folder'])/'job.json'))
        overrides.setdefault(job['original_folder'],{}).update(values)
    for job in read(R/'artifacts/qwen35_evidence_priority_round593_20261114/tb_claw_extension_round626_20261119/registration.json')['jobs']:
        if job['variant']=='base':continue
        name='tb' if job['domain']=='tb' else 'claw_'+job['variant']
        groups.setdefault(name,{}).setdefault(job['seed'],{})['fcd']=Path(job['folder'])
    reference=read(D/'base_reference.json')['all_complete_base_means'];summary={}
    for domain,seeds in groups.items():
        rows=[]
        for seed,arms in sorted(seeds.items()):
            folder=arms.get('fcd')
            if folder is None:continue
            spec=read(folder/'job.json')
            if not spec:continue
            original=score_rows(spec);merged=dict(original);merged.update(overrides.get(str(folder),{}))
            mean=lambda values:sum(v[0] for v in values.values())/sum(v[1] for v in values.values()) if values else None
            rows.append(dict(seed=seed,completed=len(merged),planned=len(spec['tasks']),
                complete=len(merged)==len(spec['tasks']),before=mean(original),after=mean(merged),
                repaired_tasks=len(overrides.get(str(folder),{})),original_folder=str(folder)))
        full=[r for r in rows if r['complete']]
        base=reference['claw' if domain.startswith('claw_') else domain]['mean']
        average=statistics.mean(r['after'] for r in full) if full else None
        summary[domain]=dict(base_historical_mean=base,fcd_complete_seed_mean=average,
            delta=average-base if average is not None else None,complete_seeds=[r['seed'] for r in full],runs=rows,
            comparison='Historical Base mean versus complete method seeds; unpaired descriptive comparison.')
    (D/'benchmark_summary.json').write_text(json.dumps(dict(at=time.time(),benchmarks=summary),indent=2))


def runtime_summary():
    waits=[]
    path=D/'native_admission.jsonl'
    if path.exists():
        for line in path.open():
            if line.endswith('\n'):waits.append(json.loads(line)['wait_seconds'])
    calls=errors=0;longest=0.
    for path in (D/'jobs').glob('*/physical_calls.jsonl'):
        for line in path.open():
            if not line.endswith('\n'):continue
            row=json.loads(line);calls+=1;errors+=row.get('status')!=200
            longest=max(longest,row.get('seconds') or 0)
    (D/'runtime_validation.json').write_text(json.dumps(dict(at=time.time(),native_requests=len(waits),
        native_admission_mean_seconds=statistics.mean(waits) if waits else None,
        native_admission_max_seconds=max(waits,default=0),gateway_calls=calls,gateway_errors=errors,
        gateway_max_response_seconds=longest),indent=2))


def main():
    first=json.loads((D/'coordinator_supervisor.json').read_text())['supervisor_pid']
    while live(first):
        summarize();runtime_summary();time.sleep(60)
    env={k:v for k,v in os.environ.items() if k.lower() not in ['http_proxy','https_proxy','all_proxy']}
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',LITELLM_LOCAL_MODEL_COST_MAP='True')
    subprocess.run(['/usr/bin/python',str(R/'scripts/process_supervisor_round457.py'),'--state',str(D/'outage_coordinator_supervisor.json'),'--',
        '/usr/bin/python',str(R/'scripts/recover_method_round627.py')],cwd=R,env=env,check=True)
    summarize()
    runtime_summary()
    (D/'recovery_finished.json').write_text(json.dumps(dict(at=time.time(),result=json.loads((D/'finished.json').read_text())),indent=2))
    for name in ['local_model','audio','embeddings','skills_assets']:
        path=D/(name+'_supervisor.json')
        if path.exists():
            pid=json.loads(path.read_text())['supervisor_pid']
            if live(pid):os.kill(pid,signal.SIGTERM)


if __name__=='__main__':main()
