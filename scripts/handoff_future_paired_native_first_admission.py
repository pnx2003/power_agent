"""Authorized future-only native-first independent model queue handoff."""
import json,os,signal,subprocess,time
from pathlib import Path
from scripts.shared_endpoint_actor_reservations import locked_registry,process_live
from scripts.queue_paired_initial_external_pilot import ROOT,PYTHON,utc
RECEIPT=ROOT/'artifacts/paired_native_first_admission_handoff_20261012.json'
SOURCES=[('high','paired_initial_external_remaining_training_queue_20261011.json','scripts.queue_paired_initial_external_remaining_training'),
         ('low','paired_L8192_training_queue_20261012.json','scripts.queue_paired_L8192_training')]
def save(p,j):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(j,indent=2)+'\n');q.replace(p)
def main():
    if RECEIPT.exists():raise RuntimeError('Handoff already recorded; do not repeat')
    receipt=dict(at=utc(),scope='Future-only scheduler native-first admission; no live actor or native canary stopped',masters_before={},groups_handed_off=[],groups_preserved=[])
    with locked_registry()as registry:
        receipt['registry_before']=json.loads(json.dumps(registry))
        masters=[];targets=[]
        for label,name,module in SOURCES:
            path=ROOT/'artifacts'/name;m=json.loads(path.read_text());masters.append((label,path,m,module));receipt['masters_before'][label]=m
            for r in m['groups']:
                if r['phase']not in ('running','running_group_owner'):continue
                p=Path(r['manifest']);pid=r.get('pid')
                claimed=any(x['owner_pid']==pid for x in registry['reservations'])
                if p.exists()or claimed or not process_live(pid):
                    receipt['groups_preserved'].append(dict(task=r['task'],pid=pid,manifest_exists=p.exists(),owner_claimed=claimed));continue
                cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
                if 'scripts.run_paired_initial_external_group_queue'not in cmd:raise RuntimeError('Unexpected pending owner command')
                targets.append((label,r,pid,cmd))
        save(RECEIPT,receipt)
        # Stop only schedulers and controllers with no native/actor manifest
        # and no reservation, with acquire races excluded by the shared lock.
        for label,path,m,module in masters:
            if process_live(m['pid']):os.kill(m['pid'],signal.SIGTERM)
        for label,r,pid,cmd in targets:os.kill(pid,signal.SIGTERM)
        time.sleep(1)
        if any(process_live(m['pid'])for label,path,m,module in masters)or any(process_live(pid)for label,r,pid,cmd in targets):raise RuntimeError('Old pending owner remains live; no duplicate launch')
        for label,r,pid,cmd in targets:
            if Path(r['manifest']).exists():raise RuntimeError('Pending owner initialized native work during handoff; preserve evidence')
            r.setdefault('controller_owner_history',[]).append(dict(pid=pid,stopped_at=utc(),actual_command=cmd,reason='Unstarted bundle admission replaced with zero-model native-first independent model admission'))
            if '--native-first-model-admission'not in r['argv']:r['argv'].append('--native-first-model-admission')
            logfile=ROOT/f'artifacts/paired_native_first_{label}_{r["task"]}_20261012.log'
            with logfile.open('a')as stream:child=subprocess.Popen(r['argv'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,env=dict(os.environ,LITELLM_LOCAL_MODEL_COST_MAP='True'),start_new_session=True)
            r.update(pid=child.pid,log=str(logfile),phase='running'if label=='low'else'running_group_owner',native_first_handoff_at=utc())
            receipt['groups_handed_off'].append(dict(stratum=label,task=r['task'],old_pid=pid,new_pid=child.pid,argv=r['argv']))
        for label,path,m,module in masters:
            save(path,m)
    for label,path,m,module in masters:
        logfile=ROOT/f'artifacts/paired_native_first_{label}_parent_resume_20261012.log'
        with logfile.open('a')as stream:parent=subprocess.Popen([PYTHON,'-u','-m',module,'--resume','--native-first-model-admission'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,env=dict(os.environ,LITELLM_LOCAL_MODEL_COST_MAP='True'),start_new_session=True)
        receipt.setdefault('new_parent_pids',{})[label]=parent.pid
    receipt['launch_completed_at']=utc();save(RECEIPT,receipt)
    print(json.dumps(dict(receipt=str(RECEIPT),parents=receipt['new_parent_pids'],groups=receipt['groups_handed_off'])))
if __name__=='__main__':main()
