import json
import time

import pytest


def test_quota_refresh_preserves_active_creation_cooldown(tmp_path,monkeypatch):
    from power_agent import agentbay_key_pool_round395 as pool
    monkeypatch.setattr(pool,'DIRECTORY',tmp_path)
    monkeypatch.setattr(pool,'STATE',tmp_path/'state.json')
    monkeypatch.setattr(pool,'AUDIT',tmp_path/'audit.json')
    deadline=time.time()+90
    pool.STATE.write_text(json.dumps(dict(keys={'000001':dict(count=64,pending=1,enabled=True,cooldown_until=deadline)},sessions={})))
    pool.AUDIT.write_text(json.dumps(dict(at='new audit',keys=[dict(key_id='000001',active_sessions=3,list_success=True)])))
    with pool.locked() as state:
        assert state['keys']['000001']['count']==3
        assert state['keys']['000001']['cooldown_until']==deadline


def test_pool_contention_is_recognized_as_transient_by_native_harness(tmp_path,monkeypatch):
    from agentbay import AgentBay
    from power_agent import agentbay_key_pool_round395 as pool
    for method in ['create','get','delete']:monkeypatch.setattr(AgentBay,method,getattr(AgentBay,method))
    monkeypatch.setattr(AgentBay,'_key_pool_round395',False,raising=False)
    for name,filename in [('PRIVATE','private.json'),('STATE','state.json'),('AUDIT','audit.json')]:
        monkeypatch.setattr(pool,name,tmp_path/filename)
    monkeypatch.setattr(pool,'DIRECTORY',tmp_path)
    pool.PRIVATE.write_text(json.dumps(dict(keys=['test-key-000001'])))
    pool.STATE.write_text(json.dumps(dict(keys={'000001':dict(count=64,pending=0,enabled=True,cooldown_until=0)},sessions={})))
    monkeypatch.setenv('AGENTBAY_KEY_IDS','000001');monkeypatch.setenv('AGENTBAY_KEY_SOFT_CAP','64')
    pool.install()
    with pytest.raises(RuntimeError,match='capacity is temporarily unavailable'):
        AgentBay(api_key='test-key-000001').create()
