"""One explicitly authorized scheduling handoff of an unstarted f8 Q36 waiter."""
import json,os,signal,subprocess,time
from pathlib import Path
from scripts.shared_endpoint_actor_reservations import locked_registry,process_live
from scripts.queue_paired_initial_external_pilot import PYTHON,utc
ROOT=Path('/cpfs01/pnx/power_agent')
MASTER=ROOT/'artifacts/paired_L8192_training_queue_20261012.json'
RECEIPT=ROOT/'artifacts/paired_L8192_f8_original145_handoff_20261012.json'
ENDPOINT='http://109.22.128.145:18600/v1'
def write(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)
def replace(argv,key,value):
    result=list(argv);result[result.index(key)+1]=value;return result
def command(pid):return Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
def main():
    if RECEIPT.exists():raise RuntimeError('One-off handoff receipt exists; do not repeat')
    proof=json.loads((ROOT/'artifacts/paired_ready_original145_capacity_readback_20261012.json').read_text())
    paths=[r['model_info']for r in proof['model_readbacks']]
    if len(paths)!=2 or paths[0]['model_path']!=paths[1]['model_path'] or paths[0]['tokenizer_path']!=paths[1]['tokenizer_path']:raise RuntimeError('Same model/tokenizer endpoint readback required')
    with locked_registry() as registry:
        master=json.loads(MASTER.read_text());record=next(r for r in master['groups']if r['task']=='task_000000_f8baca82')
        path=Path(record['manifest']);group=json.loads(path.read_text());pilot=next(p for p in group['pilots']if p['label']=='q36');other=next(p for p in group['pilots']if p['label']=='q35')
        if pilot.get('pid')!=722294 or group['pid']!=722213 or master['pid']!=723393:raise RuntimeError('Actual waiting owners changed; no blind PID handoff')
        if other['phase']!='completed' or pilot['phase']!='running' or Path(pilot['trial_dir']).exists():raise RuntimeError('Only an uninitialized waiter may change host; completed Q35 remains untouched')
        if any(r['job']==pilot['name']for r in registry['reservations']):raise RuntimeError('Waiter acquired actor capacity; do not stop it')
        if sum(r['slots']for r in registry['reservations']if r['endpoint']=='109.22.128.145:18600')>2:raise RuntimeError('145 no longer has two available slots')
        receipt=dict(at=utc(),scope='Scheduler-only endpoint reassignment, no actor restarted, completed Q35 retained',master_before=master,group_before=group,registry_before=registry,
            old_owner_commands={str(pid):command(pid)for pid in [master['pid'],group['pid'],pilot['pid']]},same_model_tokenizer_readback=proof)
        write(RECEIPT,receipt)
        # Lock excludes a simultaneous pair capacity acquire while the untouched
        # unstarted waiter is stopped. No live actor process is signalled.
        for pid in [master['pid'],group['pid'],pilot['pid']]:os.kill(pid,signal.SIGTERM)
        time.sleep(1)
        if any(process_live(pid)for pid in [master['pid'],group['pid'],pilot['pid']]):raise RuntimeError('Old lifecycle owner did not exit; do not launch duplicate')
        pilot.setdefault('scheduling_handoff_history',[]).append(dict(at=utc(),old_pid=pilot['pid'],old_api_base=pilot['api_base'],old_argv=pilot['argv'],reason='First ready waiter uses idle same-model145; no outcome-based task selection'))
        pilot.update(api_base=ENDPOINT,argv=replace(pilot['argv'],'--api-base',ENDPOINT),phase='pending_scheduler_handoff')
        group['scheduling_handoff_pending']=dict(at=utc(),only_model='q36',old_endpoint=record['q36_endpoint'],new_endpoint=ENDPOINT)
        write(path,group)
        record.setdefault('controller_owner_history',[]).append(dict(pid=record['pid'],stopped_at=utc(),reason='Resume only unstarted Q36 with host145; completed Q35 adopted',actual_argv=record['argv']))
        record.update(q36_endpoint=ENDPOINT,argv=replace(record['argv'],'--q36-api-base',ENDPOINT))
        record['argv'].append('--resume-existing-pilots')
        logpath=ROOT/'artifacts/paired_initial_external_L8192-f8baca82_original145_group_queue_20261012.log'
        with logpath.open('a')as log:
            child=subprocess.Popen(record['argv'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,LITELLM_LOCAL_MODEL_COST_MAP='True'),start_new_session=True)
        record.update(pid=child.pid,log=str(logpath),phase='running',scheduler_handoff_at=utc())
        write(MASTER,master)
        receipt.update(new_group_pid=child.pid,new_group_argv=record['argv'],completed_q35_pid_unchanged=other['pid']);write(RECEIPT,receipt)
    # Resume adopts real new group PID rather than the old asyncio child handle.
    with (ROOT/'artifacts/paired_L8192_training_queue_original145_resume_20261012.log').open('a')as log:
        parent=subprocess.Popen([PYTHON,'-u','-m','scripts.queue_paired_L8192_training','--resume'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,LITELLM_LOCAL_MODEL_COST_MAP='True'),start_new_session=True)
    receipt.update(new_parent_pid=parent.pid,handoff_launch_completed_at=utc());write(RECEIPT,receipt)
    print(json.dumps(dict(new_group_pid=child.pid,new_parent_pid=parent.pid,receipt=str(RECEIPT))))
if __name__=='__main__':main()
