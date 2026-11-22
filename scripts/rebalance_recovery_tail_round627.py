"""Move unstarted TB tasks out of running batches while adopting live trials."""
import collections
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

R=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(R))
from scripts import recover_method_round627 as repair

D=repair.D


def main():
    owner=repair.read(D/'acceleration_eight_supervisor.json')
    os.kill(owner['child_pid'],signal.SIGSTOP)
    state=repair.read(D/'status.json')
    registration=repair.read(D/'registration.json')
    repair.write(D/'registration_before_tail_rebalance.json',registration)
    repair.write(D/'status_before_tail_rebalance.json',state)
    config=repair.read(D/'acceleration.json')
    jobs=copy.deepcopy(registration['jobs'])
    added=[];transfers=[];retired=[]
    def launch(folder,label):
        with (folder/'dispatch.log').open('ab') as log:
            return subprocess.Popen([str(repair.PY),str(R/'scripts/process_supervisor_round457.py'),
                '--state',str(folder/(label+'_supervisor.json')),'--',str(repair.PY),
                str(R/'scripts/run_priority_job_round593.py'),'--job',str(folder/'job.json')],
                cwd=R,env=repair.environment(),stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    for job in jobs:
        if job['domain']!='tb' or job['id'] not in state['active']:
            continue
        folder=Path(job['folder']);spec=repair.read(folder/'job.json')
        manifest=repair.read(folder/'terminal_manifest.json')
        unstarted=[t for t in spec['tasks'] if t not in {r['task'] for r in manifest['rows']}]
        if not unstarted:
            continue
        info=state['active'][job['id']]
        supervisor=repair.read(folder/'supervisor.json')
        # Freeze the owner first, then the dispatch loop. Trial processes continue.
        os.kill(info['supervisor_pid'],signal.SIGSTOP)
        os.kill(supervisor['child_pid'],signal.SIGSTOP)
        manifest=repair.read(folder/'terminal_manifest.json')
        unstarted=[t for t in spec['tasks'] if t not in {r['task'] for r in manifest['rows']}]
        for task in unstarted:
            name=job['id']+f'_tail{len(added):02d}'
            target=D/'jobs'/name
            def relocate(value):
                if isinstance(value,str):return value.replace(str(folder),str(target))
                if isinstance(value,list):return [relocate(v) for v in value]
                if isinstance(value,dict):return {k:relocate(v) for k,v in value.items()}
                return value
            cloned=relocate(copy.deepcopy(spec))
            cloned.update(id=name,folder=str(target),tasks=[task],concurrency=1,
                live_trial_limit=1,per_backend_live_trial_limit=1,
                environment_preparation_limit=1,port=27000+len(added))
            repair.write(target/'job.json',cloned)
            selection=repair.read(folder/'selection.json')
            repair.write(target/'selection.json',dict(original_folder=job['original_folder'],
                parent_job=job['id'],tasks={task:selection['tasks'][task]}))
            added.append(dict(job,id=name,folder=str(target),planned=1,workers=1,parent_job=job['id']))
        spec['tasks']=[t for t in spec['tasks'] if t not in unstarted]
        job['planned']=len(spec['tasks'])
        repair.write(folder/'job_before_tail_rebalance.json',repair.read(folder/'job.json'))
        repair.write(folder/'job.json',spec)
        # The new official runner recognizes existing trial PIDs in the manifest.
        os.kill(supervisor['child_pid'],signal.SIGKILL)
        proc=launch(folder,'tail_resume')
        state['active'][job['id']]=dict(supervisor_pid=proc.pid,host=info['host'],adopted=True)
        retired.append(info['supervisor_pid'])
        transfers.append(dict(job=job['id'],running_trials=[r['pid'] for r in manifest['rows']
            if r.get('pid') and Path('/proc') .joinpath(str(r['pid'])).exists()],
            unstarted=unstarted,new_supervisor=proc.pid))
    def roster(rows):
        result=collections.Counter()
        for job in rows:
            f=Path(job['folder'])
            spec=repair.read(f/('job_before_tail_rebalance.json' if
                rows is registration['jobs'] and (f/'job_before_tail_rebalance.json').exists() else 'job.json'))
            result.update((job['original_folder'],t) for t in spec['tasks'])
        return result
    assert roster(registration['jobs'])==roster(jobs+added)
    assert sum(j['planned'] for j in jobs+added)==390
    repair.write(D/'registration.json',dict(jobs=jobs+added))
    config.update(adopted=state['active'],finished_workers=state['finished_workers'])
    config.setdefault('retired_supervisors',[]).extend(retired+[owner['supervisor_pid']])
    repair.write(D/'acceleration.json',config)
    repair.write(D/'tail_rebalance.json',dict(at=time.time(),extracted_tasks=len(added),
        retained_task_count=390,transfers=transfers,policy='Only tasks absent from the live manifest are moved; running trial PIDs are adopted without restarting their rollouts.'))
    with (D/'acceleration_tail.log').open('ab') as log:
        proc=subprocess.Popen(['/usr/bin/python',str(R/'scripts/process_supervisor_round457.py'),
            '--state',str(D/'acceleration_tail_supervisor.json'),'--','/usr/bin/python',
            str(R/'scripts/accelerate_method_recovery_round627.py')],cwd=R,env=repair.environment(),
            stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    print(json.dumps(dict(extracted_tasks=len(added),adopted_batches=len(transfers),supervisor_pid=proc.pid)))


if __name__=='__main__':main()
