"""Shared AgentBay allocation pool; existing sessions stay on their owning key."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import time

PRIVATE=Path('/cpfs01/pnx/.codex_lhy/agentbay_key_pool_round395.json')
DIRECTORY=Path('/cpfs01/pnx/power_agent/artifacts/agentbay_key_pool_round395')
STATE=DIRECTORY/'allocation_state.json'
AUDIT=DIRECTORY/'audit.json'
OWNERS=DIRECTORY/'owners'

@contextmanager
def locked():
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    with (DIRECTORY/'allocation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        data=json.loads(STATE.read_text()) if STATE.exists() else dict(keys={},sessions={})
        if AUDIT.exists():
            audit=json.loads(AUDIT.read_text())
            if data.get('audit_at')!=audit['at']:
                for row in audit['keys']:
                    previous=data['keys'].get(row['key_id'],{})
                    data['keys'][row['key_id']]=dict(count=row['active_sessions'],pending=data['keys'].get(row['key_id'],{}).get('pending',0),
                        enabled=bool(row['list_success'] and row.get('create_success',True)),
                        cooldown_until=previous.get('cooldown_until',0))
                data['audit_at']=audit['at']
        yield data
        temp=STATE.with_name(STATE.name+'.tmp-'+str(os.getpid())+'-'+str(time.time_ns()));temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(STATE)

def install():
    from agentbay import AgentBay
    if getattr(AgentBay,'_key_pool_round395',False):return
    keys={key[-6:]:key for key in json.loads(PRIVATE.read_text())['keys']}
    selected_ids=set(filter(None,os.environ.get('AGENTBAY_KEY_IDS','').split(','))) or set(keys)
    soft_cap=int(os.environ.get('AGENTBAY_KEY_SOFT_CAP','200'))
    original_create,original_get,original_delete=AgentBay.create,AgentBay.get,AgentBay.delete

    def create(self,params=None):
        attempted=set()
        last=None
        while len(attempted)<len(keys):
            with locked() as data:
                available=[k for k in keys if k in selected_ids and k not in attempted and data['keys'].get(k,{}).get('enabled',False)
                    and data['keys'][k].get('cooldown_until',0)<=time.time()
                    and data['keys'][k]['count']+data['keys'][k]['pending']<soft_cap]
                if not available:break
                selected=min(available,key=lambda k:(data['keys'][k]['count']+data['keys'][k]['pending'],k))
                data['keys'][selected]['pending']+=1
            attempted.add(selected)
            client=self if self.api_key==keys[selected] else AgentBay(api_key=keys[selected])
            try:
                last=original_create(client,params)
            except Exception:
                with locked() as data:data['keys'][selected]['pending']=max(0,data['keys'][selected]['pending']-1)
                raise
            with locked() as data:
                row=data['keys'][selected];row['pending']=max(0,row['pending']-1)
                if last.session:
                    row['count']+=1
                    data['sessions'][last.session.session_id]=selected
                    OWNERS.mkdir(exist_ok=True)
                    (OWNERS/(last.session.session_id+'.json')).write_text(json.dumps(dict(key_id=selected)))
                else:
                    error=str(last.error_message or '').lower()
                    row['last_error']=str(last.error_message or '').replace(keys[selected],'<key>')[-600:]
                    if 'exceed limit' in error or 'concurrency limit' in error or 'system is creating resources' in error:
                        row['cooldown_until']=time.time()+90
                    elif 'unauthorized' in error or 'invalid api' in error:
                        row['enabled']=False
            if last.session:return last
        # Keep SDK failure semantics when no pooled key has capacity.
        if last is not None:return last
        if soft_cap<200 or selected_ids!=set(keys):
            raise RuntimeError('Selected AgentBay key pool capacity is temporarily unavailable (session cap or creation cooldown); retry later')
        return original_create(self,params)

    def owner(session_id):
        record=OWNERS/(session_id+'.json')
        if record.exists():return json.loads(record.read_text())['key_id']
        with locked() as data:return data['sessions'].get(session_id)

    def get(self,session_id,*args,**kwargs):
        key_id=owner(session_id)
        client=AgentBay(api_key=keys[key_id]) if key_id in keys and self.api_key!=keys[key_id] else self
        return original_get(client,session_id,*args,**kwargs)

    def delete(self,session,*args,**kwargs):
        key_id=owner(session.session_id)
        client=AgentBay(api_key=keys[key_id]) if key_id in keys and self.api_key!=keys[key_id] else self
        result=original_delete(client,session,*args,**kwargs)
        if result.success and key_id:
            with locked() as data:
                if session.session_id in data['sessions']:
                    del data['sessions'][session.session_id]
                    data['keys'][key_id]['count']=max(0,data['keys'][key_id]['count']-1)
                (OWNERS/(session.session_id+'.json')).unlink(missing_ok=True)
        return result

    AgentBay.create,AgentBay.get,AgentBay.delete=create,get,delete
    AgentBay._key_pool_round395=True
