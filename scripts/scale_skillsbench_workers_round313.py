"""Prepare eight additional official-harness VMs while current trials continue."""
import concurrent.futures
import argparse
import json
import os
from pathlib import Path
import sys
import threading

ROOT=Path('/cpfs01/pnx/power_agent')
D=ROOT/'artifacts/skillsbench_official_round312_20261019'
os.environ['SKILLSBENCH_RUN_DIR']=str(D)
os.environ['SKILLSBENCH_RUN_TAG']='round312'
sys.path.insert(0,str(ROOT))
from scripts import run_skillsbench_official_round310 as base

parser=argparse.ArgumentParser()
parser.add_argument('--start-index',type=int,default=4)
parser.add_argument('--stop-index',type=int,default=8)
parser.add_argument('--state-name',default='capacity_scaleup_round313.json')
parser.add_argument('--records-name',default='reused_sessions.json')
args=parser.parse_args()
RECORDS=D/args.records_name

LOCK=threading.Lock()
state=dict(at=base.now(),phase='preparing_additional_workers',target_workers=args.stop_index*2,workers={})


def save():
    path=D/args.state_name;temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(path)


def prepare(arm,index):
    name=f'{arm}-{index}';client=base.AgentBay();session=None
    with LOCK:state['workers'][name]=dict(phase='allocating');save()
    try:
        session=base.create_vm(client,arm,index)
        with LOCK:state['workers'][name].update(phase='preparing_runtime',session_id=session.session_id);save()
        base.bootstrap(session,name)
        with LOCK:
            records=json.loads(RECORDS.read_text()) if RECORDS.exists() else []
            if not any(r['worker']==name for r in records):
                records.append(dict(worker=name,session_id=session.session_id,success=True,prepared_at=base.now()))
                RECORDS.write_text(json.dumps(records,indent=2)+'\n')
            state['workers'][name].update(phase='ready',ready_at=base.now());save()
    except Exception as exc:
        with LOCK:state['workers'][name].update(phase='failed',error=str(exc)[:1000]);save()
        if session is not None:client.delete(session)


def main():
    for name in ('runtime.tar.gz','tasks.tar.gz'):
        path=D/name
        if not path.exists():path.symlink_to(ROOT/'artifacts/skillsbench_official_round310_20261019'/name)
    existing={r['worker'] for r in json.loads(RECORDS.read_text()) if r.get('success')} if RECORDS.exists() else set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures=[pool.submit(prepare,arm,i) for arm in ('base','thought05') for i in range(args.start_index,args.stop_index) if f'{arm}-{i}' not in existing]
        for future in futures:future.result()
    with LOCK:state.update(phase='ready' if all(r['phase']=='ready' for r in state['workers'].values()) else 'partly_prepared',finished_at=base.now());save()


if __name__=='__main__':main()
