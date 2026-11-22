"""Catch newly finished ungraded original tasks, without rerunning graded failures."""
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
ROOT=Path('/cpfs01/pnx/power_agent');ART=ROOT/'artifacts'
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from scripts import refill_missing_scores_round289 as driver
from scripts.shared_endpoint_actor_reservations import process_live


def main():
    children=[]
    while True:
        m=driver.read(driver.MANIFEST);old=driver.read(ART/f'tb21_manifest_{driver.PREVIOUS}.json');analysis=driver.read(ART/f'tb21_analysis_{driver.PREVIOUS}.json')
        known={(r['arm'],r['task']) for r in m['rows']}
        for record in analysis['records']:
            key=(record['arm'],record['task'])
            if record['arm'] not in ['length_thought_native','native_screen_feedback_recipe'] or key in known or record['valid'] or record['phase']!='terminal':continue
            previous=next(r for r in old['rows'] if (r['arm'],r['task'])==key)
            source=Path(previous.get('source_snapshot',old['source_snapshot']))
            target=driver.SOURCE/'late_origins'/(source.name+'--'+record['task'])
            shutil.copytree(source,target,ignore=shutil.ignore_patterns('__pycache__'))
            support=(ROOT/'scripts/infra_support_round289.py').read_text()
            support=support.replace("'reshard-c4-data'}","'reshard-c4-data','winning-avg-corewars','sam-cell-seg'}")
            (target/'scripts/infra_support_round289.py').write_text(support)
            shutil.copyfile(Path(old['source_snapshot'])/'scripts/tb21_two_machine_round68.py',target/'scripts/infra_driver_round289.py')
            c=driver.read(previous['configuration']);name=f'tb21-{record["arm"]}-{record["task"]}-{driver.TAG}'
            endpoint=driver.ENDPOINTS[len(m['rows'])%len(driver.ENDPOINTS)]
            c.update(trial_name=name,trials_dir=str(ART/f'tb21_trials_{driver.TAG}'))
            c['agent']['concurrency_group']=name;c['agent']['kwargs'].update(api_base=endpoint,
                repair_index_path=str(target/'repair_memory.json'),experience_index_path=str(target/'compiled_training_experience.json'))
            c['environment']['import_path']='scripts.infra_support_round289:RefillEnvironment'
            c['environment']['kwargs']['infrastructure_task']=record['task']
            config=ART/f'tb21_configs_{driver.TAG}'/(name+'.json');driver.write(config,c)
            error=record.get('exception');kind=error.get('exception_type') if isinstance(error,dict) else error
            row=dict(name=name,arm=record['arm'],task=record['task'],seed=previous['seed'],endpoint=endpoint,
                pool='infrastructure-refill',configuration=str(config),outcome=str(Path(c['trials_dir'])/name/'outcome.json'),
                policy_source=str(target),original_policy_source=str(source),original_outcome=previous['outcome'],reason=kind,
                original_configuration=previous['configuration'],old_valid=False,late_registered_at=driver.now())
            m['rows'].append(row);known.add(key);driver.write(driver.MANIFEST,m)
            with (driver.DEST/(name+'.log')).open('ab') as log:
                process=subprocess.Popen([driver.PYTHON,str(driver.SOURCE/'refill_missing_scores_round289.py'),'--trial',name],cwd=ROOT,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
            children.append((row,process))
        driver.write(driver.DEST/'late_refills_queue.json',dict(at=driver.now(),pid=__import__('os').getpid(),
            original_terminal=analysis['new_terminal'],original_planned=analysis['new_planned'],
            rows=[dict(r,pid=p.pid,exit_code=p.poll()) for r,p in children]))
        driver.analyze()
        initial_queue=driver.DEST/'queue.json'
        initial_live=[]
        if initial_queue.exists():initial_live=[r for r in driver.read(initial_queue)['rows'] if process_live(r['pid'])]
        if analysis['new_terminal']==analysis['new_planned'] and not initial_live and all(p.poll() is not None for r,p in children):break
        time.sleep(30)
    driver.write(driver.DEST/'late_monitor_terminal.json',dict(at=driver.now(),all_original_tasks_ended=True))


if __name__=='__main__':main()
