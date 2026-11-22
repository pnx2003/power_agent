"""Hand finished secondary VMs to the primary cohort without sharing live tasks."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path

POOL=Path(os.environ.get('SKILLSBENCH_VM_POOL','/cpfs01/pnx/power_agent/artifacts/progress_confirmation_round375_20261025/reusable_vm_pool_round376.json'))


@contextmanager
def locked():
    with POOL.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        data=json.loads(POOL.read_text()) if POOL.exists() else dict(sessions={})
        yield data
        temp=POOL.with_name(POOL.name+'.tmp-'+str(os.getpid())+'-'+str(__import__('time').time_ns()));temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(POOL)


def offer(session_id,source,once=False):
    with locked() as data:
        row=data['sessions'].setdefault(session_id,dict(source=str(source),owner='primary-pool'))
        if once:
            offered=row.setdefault('offered_once_from',[])
            if str(source) in offered:return
            offered.append(str(source))
        if row['owner']==str(source):row.update(source=str(source),owner='primary-pool')


def claim(destination):
    try:
        manifest=json.loads((Path(destination)/'manifest.json').read_text())
        needed={r['task'] for r in manifest.get('rows',[]) if not r.get('valid')}
    except (OSError,ValueError):needed=set()
    with locked() as data:
        available=sorted(data['sessions'].items(),key=lambda item: -len(needed.intersection(item[1].get('prepared_tasks',[]))))
        for session_id,row in available:
            if row['owner']=='primary-pool':
                row['owner']=str(destination)
                return session_id


def moved_elsewhere(session_id,destination):
    with locked() as data:
        row=data['sessions'].get(session_id)
        return row is not None and row['owner']!=str(destination)
