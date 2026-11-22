"""Reload failed runtime cohorts while preserving every completed outcome."""
import json
import os
from pathlib import Path
import signal
import time

R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'new_bench_runtime_repair_round550_20261108'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def live(pid,needle):
    try:return needle.encode() in (Path('/proc')/str(pid)/'cmdline').read_bytes()
    except OSError:return False
def main():
    audit=read(D/'session_audit.json')['sessions']
    campaigns=['glm_new_benchmarks_round548_20261107','local_qwen35_new_benchmarks_round549_20261107']
    paused=[];events=[];retire=[]
    try:
        for name in campaigns:
            state=read(A/name/'finish_supervisor.json');pid=state.get('child_pid')
            if live(pid,'finish_glm_new_benchmarks_round548.py'):
                os.kill(pid,signal.SIGSTOP);paused.append(pid)
        for name in campaigns:
            for kind in ['deepswe','saas']:
                folder=A/name;state=read(folder/(kind+'_supervisor.json'));pid=state.get('supervisor_pid')
                sessions=[x for x in audit if x['campaign']==name and x['benchmark']==kind]
                expired=bool(sessions) and all(x['available'] is False for x in sessions)
                phases=[w['phase'] for w in read(folder/(kind+'_queue.json')).get('workers',{}).values()]
                qwen=name.startswith('local_qwen35')
                # Qwen's active batch crossed a long serving outage; SaaS is
                # restarted only at its environment-preparation boundary.
                serving_outage=qwen and kind=='deepswe'
                idle_boundary=qwen and kind=='saas' and all(p in ['preparing','waiting_for_model','infrastructure_error'] for p in phases)
                if not (expired or serving_outage or idle_boundary):continue
                active=[]
                if kind=='deepswe':
                    for path in Path('/proc').glob('[0-9]*/cmdline'):
                        try:args=path.read_bytes().decode(errors='replace').split('\0')
                        except OSError:continue
                        if str(R/'scripts/run_deepswe_trial_round537.py') not in args or '--job' not in args:continue
                        job=Path(args[args.index('--job')+1])
                        if str(folder/kind) not in str(job):continue
                        task=args[args.index('--task')+1];attempt=int(args[args.index('--attempt')+1])
                        active.append((job.parent/'tasks'/task/f'outcome_{attempt}.json',task,attempt))
                if live(pid,str(folder/(kind+'_supervisor.json'))):os.kill(pid,signal.SIGTERM)
                deadline=time.time()+40
                while live(pid,str(folder/(kind+'_supervisor.json'))) and time.time()<deadline:time.sleep(.2)
                if live(pid,str(folder/(kind+'_supervisor.json'))):raise RuntimeError('Cohort cleanup did not finish')
                for target,task,attempt in active:
                    if not target.exists():
                        target.write_text(json.dumps(dict(at=time.time(),task=task,arm=target.parents[2].name,
                            valid=False,score=None,exception='ExpiredWorkerSession' if expired else 'ModelServingOutage',
                            runtime_repair550=True,attempt=attempt),indent=2)+'\n')
                # Fresh48-hour leases replace expired/near-expiry workers.
                session_file=folder/(kind+'_worker_sessions.json')
                if session_file.exists():
                    old=read(session_file);(D/(name+'_'+kind+'_old_sessions.json')).write_text(json.dumps(old,indent=2)+'\n')
                    session_file.write_text('{}\n')
                retire.extend(x['session_id'] for x in sessions if x['available'] is True)
                events.append(dict(campaign=name,benchmark=kind,reason='expired_sessions' if expired else 'serving_outage' if serving_outage else 'idle_boundary_before_lease_expiry',interrupted_trials=len(active)))
    finally:
        for pid in paused:
            if live(pid,'finish_glm_new_benchmarks_round548.py'):os.kill(pid,signal.SIGCONT)
        (D/'cohort_reloads.json').write_text(json.dumps(dict(at=time.time(),events=events,retire_sessions=retire),indent=2)+'\n')
    if retire:
        for key in list(os.environ):
            if key.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(key)
        os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL'
        from power_agent.agentbay_key_pool_round395 import install,PRIVATE
        install()
        from agentbay import AgentBay
        from loguru import logger
        logger.remove();key=read(PRIVATE)['keys'][0]
        for sid in retire:
            client=AgentBay(api_key=key);session=client.get(sid).session
            if session:client.delete(session)
    print(json.dumps(dict(reloaded=len(events),retired=len(retire))))
if __name__=='__main__':main()
