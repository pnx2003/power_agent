import asyncio
import json
from unittest.mock import patch

from power_agent import experiment_priority_round376 as priority
from power_agent.native_request_slots_round348 import native_request_slot
from scripts import shared_endpoint_actor_reservations as registry


def test_priority_benchmarks_run_while_skills_secondary_stays_deferred(tmp_path):
    schedule=tmp_path/'schedule.json';schedule.write_text(json.dumps({'priority_benchmarks':['terminalbench','clawarena']}))
    reuse=tmp_path/'reuse.json';reuse.write_text(json.dumps({'reuse_only_policies':['fixed_base','fixed_explore']}))
    with patch.object(priority,'SCHEDULE',schedule),patch.object(priority,'REUSE_ONLY',reuse),patch.object(priority,'primary_pending',return_value=True):
        assert not priority.defer('typed_no_loop',111,'terminalbench')
        assert not priority.defer('ablate_error_types',111,'clawarena')
        assert not priority.defer('typed_adaptive_stall',111,'skillsbench')
        assert priority.defer('typed_no_loop',111,'skillsbench')
        assert priority.defer('fixed_base',111,'terminalbench')
        assert priority.defer('fixed_explore',111,'clawarena')


def test_endpoint_override_allows_twelve_and_other_endpoint_keeps_eight(tmp_path):
    config=tmp_path/'caps.json';config.write_text(json.dumps({'endpoint_caps':{'boosted:18600':12}}))
    async def exercise(endpoint,expected):
        active=0;peak=0
        async def request(i):
            nonlocal active,peak
            async with native_request_slot(endpoint,'cap-test',i):
                active+=1;peak=max(active,peak)
                await asyncio.sleep(.025)
                active-=1
        await asyncio.gather(*(request(i) for i in range(30)))
        assert peak==expected
    with patch.object(registry,'CAP_CONFIG',config),patch.object(registry,'REGISTRY',tmp_path/'registry.json'),patch.object(registry,'LOCK',tmp_path/'registry.lock'):
        asyncio.run(exercise('http://boosted:18600/v1',12))
        asyncio.run(exercise('http://normal:18600/v1',8))
        assert json.loads((tmp_path/'registry.json').read_text())['reservations']==[]


def test_failover_only_moves_tasks_whose_pinned_endpoint_is_unavailable():
    from scripts.run_terminal_research_round335 import eligible_backends
    job={'task_endpoints':{'task':'http://down:18600'},'allow_unavailable_endpoint_failover_round381':True}
    assert eligible_backends(job,'task',{'http://ready:18600':0},8)==['http://ready:18600']
    assert eligible_backends(job,'task',{'http://down:18600':0,'http://ready:18600':0},8)==['http://down:18600']
    job['allow_unavailable_endpoint_failover_round381']=False
    assert eligible_backends(job,'task',{'http://ready:18600':0},8)==[]


def test_monitor_continues_after_malformed_record_and_waits_for_partial_line(tmp_path):
    import collections
    import datetime
    from scripts import monitor_supplements_round381 as monitor
    skills=tmp_path/'skills';journal=skills/'jobs/skills_typed_adaptive_stall_s111/physical_calls.jsonl';journal.parent.mkdir(parents=True)
    journal.write_text('broken record\n{"status":200}\n{"status":')
    claw=tmp_path/'claw';claw.mkdir();(claw/'plan.json').write_text('{"cases":[]}')
    cursor={str(journal):0};records=collections.deque();errors=collections.Counter();now=datetime.datetime.now(datetime.timezone.utc)
    with patch.object(monitor,'SKILLS',skills),patch.object(monitor,'CLAW',claw),patch.object(monitor,'CURSORS',cursor),patch.object(monitor,'RECENT_HTTP',records),patch.object(monitor,'JOURNAL_PARSE_ERRORS',errors):
        result=monitor.http_activity(now,{'jobs':[]},{})
        assert result['skillsbench']['successes']==1
        assert errors[str(journal)]==1
        with journal.open('a') as f:f.write('200}\n')
        result=monitor.http_activity(now,{'jobs':[]},{})
        assert result['skillsbench']['successes']==2
        assert errors[str(journal)]==1
