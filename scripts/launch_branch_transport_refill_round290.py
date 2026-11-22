"""One correction-specific retry for rstan's missed branch inspection path."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
ROOT=Path('/cpfs01/pnx/power_agent');sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from scripts import refill_missing_scores_round289 as batch
from scripts import validate_two_sampling_methods_round285 as summary


def main():
    children=[]
    while True:
        m=batch.read(batch.MANIFEST)
        originals=[r for r in m['rows'] if r['task']=='rstan-to-pystan' and not r.get('transport_version')]
        waiting=False
        for row in originals:
            previous=summary.outcome_summary(row['outcome']);error=previous.get('exception') or {}
            if previous['phase']!='terminal':waiting=True;continue
            if previous.get('valid') or not isinstance(error,dict) or error.get('exception_type')!='RuntimeError' or 'Could not inspect terminal' not in error.get('exception_message',''):continue
            if any(r.get('previous_refill_outcome')==row['outcome'] for r in m['rows']):continue
            assert previous.get('cleanup') is True
            source=Path(row['policy_source']);target=batch.SOURCE/'branch_transport_v2'/row['arm']
            shutil.copytree(source,target,ignore=shutil.ignore_patterns('__pycache__'))
            shutil.copyfile(ROOT/'scripts/infra_support_round289.py',target/'scripts/infra_support_round289.py')
            config=batch.read(row['configuration']);name=row['name']+'_branch_transport_v2'
            config['trial_name']=name;config['agent']['concurrency_group']=name
            config['agent']['kwargs'].update(repair_index_path=str(target/'repair_memory.json'),experience_index_path=str(target/'compiled_training_experience.json'))
            path=Path(row['configuration']).with_name(name+'.json');batch.write(path,config)
            new=dict(row,name=name,configuration=str(path),policy_source=str(target),transport_version=2,
                previous_refill_outcome=row['outcome'],outcome=str(Path(row['outcome']).parent.parent/name/'outcome.json'),
                correction='Read-only blank tmux inspections retried on exec_in_branch as well as exec, including blank exit-code-zero replies.',registered_at=batch.now())
            m['rows'].append(new);batch.write(batch.MANIFEST,m)
            with (batch.DEST/(name+'.log')).open('ab') as log:
                child=subprocess.Popen([batch.PYTHON,str(batch.SOURCE/'refill_missing_scores_round289.py'),'--trial',name],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
            children.append((new,child))
        batch.write(batch.DEST/'branch_transport_v2_queue.json',dict(at=batch.now(),pid=__import__('os').getpid(),waiting_original=waiting,
            rows=[dict(r,pid=p.pid,exit_code=p.poll()) for r,p in children]))
        if not waiting and all(p.poll() is not None for r,p in children):break
        time.sleep(30)


if __name__=='__main__':main()
