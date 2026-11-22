"""Observe real inference and coordinator health after supplement reprioritization."""
import collections
import concurrent.futures
import datetime
import json
import pathlib
import time
import urllib.request

ROOT=pathlib.Path('/cpfs01/pnx/power_agent')
OUT=ROOT/'artifacts/supplement_priority_round381_20261025'
TB=ROOT/'artifacts/progress_exploration_round355_20261025'
CLAW=ROOT/'artifacts/clawarena_phase_exploration_round367_20261025'
SKILLS=ROOT/'artifacts/progress_confirmation_round375_20261025'
CONFIG=SKILLS/'supplement_priority_round381.json'
CURSORS={}
RECENT_HTTP=collections.deque()
JOURNAL_PARSE_ERRORS=collections.Counter()

def load(p):return json.loads(p.read_text())
def bench(job):return 'terminalbench' if job.startswith('tb21-') else 'skillsbench' if job.startswith('skills_') else 'clawarena'

def http_activity(now, tb, claw):
    paths=[]
    for job in tb['jobs']:
        if job['state']!='running':continue
        manifest=TB/'jobs'/job['id']/'terminal_manifest.json'
        if manifest.exists():
            for row in load(manifest)['rows']:
                path=pathlib.Path(row['outcome']).parent/'physical-rpc.jsonl'
                if path.exists():paths.append(('terminalbench',path))
    plan=load(CLAW/'plan.json')
    for case in plan['cases']:
        if case['phase']=='running' and case['attempts']:
            paths.append(('clawarena',pathlib.Path(case['attempts'][-1]['folder'])/'physical_calls.jsonl'))
    paths.append(('skillsbench',SKILLS/'jobs/skills_typed_adaptive_stall_s111/physical_calls.jsonl'))
    stamp=now.timestamp()
    for benchmark,path in paths:
        if not path.exists():continue
        with path.open() as f:
            offset=CURSORS.get(str(path))
            if offset is None:
                f.seek(0,2);CURSORS[str(path)]=f.tell();continue
            f.seek(offset)
            while True:
                position=f.tell();line=f.readline()
                if not line:break
                if not line.endswith('\n'):
                    f.seek(position);break
                if not line.strip():continue
                try:row=json.loads(line)
                except json.JSONDecodeError:
                    JOURNAL_PARSE_ERRORS[str(path)]+=1
                    continue
                RECENT_HTTP.append((stamp,benchmark,row.get('status')))
            CURSORS[str(path)]=f.tell()
    while RECENT_HTTP and stamp-RECENT_HTTP[0][0]>180:RECENT_HTTP.popleft()
    result={b:dict(successes=0,errors=0) for b in ['terminalbench','clawarena','skillsbench']}
    for _,b,status in RECENT_HTTP:
        if status is not None and 200<=status<300:result[b]['successes']+=1
        else:result[b]['errors']+=1
    return result
def probe(endpoint):
    op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with op.open('http://'+endpoint+'/get_load',timeout=4) as f:rows=json.load(f)
        return dict(endpoint=endpoint,ready=True,running=sum(r.get('num_reqs',0) for r in rows),waiting=sum(r.get('num_waiting_reqs',0) for r in rows))
    except Exception as e:return dict(endpoint=endpoint,ready=False,error=type(e).__name__)

def sample():
    now=datetime.datetime.now(datetime.timezone.utc);config=load(CONFIG)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:loads=list(ex.map(probe,config['endpoint_caps']))
    registry=load(pathlib.Path('/tmp/power_agent_actor_reservations_round348.json'))
    slots=collections.Counter()
    for row in registry['reservations']:slots[row['endpoint']]+=row['slots']
    recent=collections.Counter()
    for row in registry['released']:
        stamp=row.get('released_at')
        if stamp and (now-datetime.datetime.fromisoformat(stamp)).total_seconds()<180:recent[bench(row['job'])]+=1
    tb=load(TB/'status.json');claw=load(CLAW/'status.json');skills=load(SKILLS/'status.json')
    http=http_activity(now,tb,claw)
    rows=load(SKILLS/'jobs/skills_typed_adaptive_stall_s111/manifest.json')['rows']
    tactive=[j for j in tb['jobs'] if j['state']=='running'];cactive=claw['running']
    fresh=all((now-datetime.datetime.fromisoformat(v['at'])).total_seconds()<100 for v in [tb,claw,skills])
    within=all(v.get('running',0)<=config['endpoint_caps'][v['endpoint']] and slots[v['endpoint']]<=config['endpoint_caps'][v['endpoint']] for v in loads)
    # A registry release proves an actual native request finished or failed;
    # retained slots prove current generation, rather than environment setup.
    conditions=dict(healthy_nodes=all(v['ready'] for v in loads),fresh_coordinators=fresh,
        caps_respected=within,terminalbench_has_native_activity=http['terminalbench']['successes']>0,
        clawarena_has_native_activity=http['clawarena']['successes']>0,
        skills_primary_has_native_activity=http['skillsbench']['successes']>0,
        no_recent_http_errors=all(v['errors']==0 for v in http.values()))
    return dict(at=now.isoformat(),loads=loads,reserved_slots=dict(slots),recent_native_releases=recent,
        terminalbench_running_batches=len(tactive),terminalbench_valid=sum(j.get('valid',0) for j in tb['jobs']),
        clawarena_running_scenarios=len(cactive),clawarena_finished=claw['finished'],clawarena_needs_attention=claw['needs_attention'],
        skills_valid=sum(bool(r.get('valid')) for r in rows),skills_running=sum(r['phase']=='running' for r in rows),
        skills_invalid_terminal=sum(r['phase']=='terminal' and not r.get('valid') for r in rows),recent_http=http,
        journal_parse_errors=dict(JOURNAL_PARSE_ERRORS),conditions=conditions,
        stable_sample=all(conditions.values()))

if __name__=='__main__':
    stable=0;count=0;maxload=collections.Counter()
    while True:
        result=sample();count+=1
        stable=stable+1 if result['stable_sample'] else 0
        for r in result['loads']:maxload[r['endpoint']]=max(maxload[r['endpoint']],r.get('running',0))
        result.update(samples=count,consecutive_stable_samples=stable,observed_peak_requests=dict(maxload),status='stable' if stable>=4 else 'observing')
        with (OUT/'monitor.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
        temp=OUT/'monitor.tmp';temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(OUT/'monitor.json')
        time.sleep(30)
