"""Recover only interrupted environments; preserve every completed official grade."""
import concurrent.futures
import json
import os
from pathlib import Path
import re
import signal
import time

ROOT=Path('/cpfs01/pnx/power_agent')
R=ROOT/'artifacts/research_supplement_round326_20261021'
AUDIT=R/'analysis_round349'


def main():
    from dotenv import load_dotenv
    from agentbay import AgentBay
    from loguru import logger
    logger.remove();logger.disable('agentbay')
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
        os.environ.pop(key,None)
    AUDIT.mkdir(exist_ok=True)
    old=json.loads((R/'analysis_round348/live_workers_before_local_registry.json').read_text())
    active_sessions=set()
    for p in (R/'jobs').glob('*/terminal_manifest.json'):
        for row in json.loads(p.read_text())['rows']:
            pid=row.get('pid');stat=Path(f'/proc/{pid}/stat') if pid else None
            if stat and stat.exists() and stat.read_text().rsplit(')',1)[1].split()[0]!='Z':
                log=Path(row['outcome']).parent/'trial.log'
                if log.exists():active_sessions.update(re.findall(r'\[agentbay\] session=(\S+)',log.read_text()))
    candidates={}
    for row in old:
        log=Path(row['outcome']).parent/'trial.log'
        ids=re.findall(r'\[agentbay\] session=(\S+)',log.read_text()) if log.exists() else []
        if ids and ids[-1] not in active_sessions:candidates[ids[-1]]=row['task']
    def cleanup(item):
        sid,task=item
        try:
            client=AgentBay();logger.disable('agentbay')
            found=client.get(sid)
            if not found.success:return dict(task=task,session_id=sid,already_unavailable=True)
            result=client.delete(found.session)
            return dict(task=task,session_id=sid,deleted=bool(result.success))
        except Exception as exc:return dict(task=task,session_id=sid,error_type=type(exc).__name__)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:receipts=list(pool.map(cleanup,candidates.items()))
    (AUDIT/'orphan_environment_cleanup.json').write_text(json.dumps(receipts,indent=2)+'\n')
    path=R/'plan.json';plan=json.loads(path.read_text());changed=[]
    priority=set(plan['terminal_priority_round345']['priority'])
    for job in plan['jobs']:
        if job['id'] not in priority or job['id']=='172_terminalbench_method_explore_first_s111':continue
        folder=R/'jobs'/job['id'];manifest=folder/'terminal_manifest.json'
        job.update(source_snapshot=str(R/'terminal_source_round348'),native_request_slot_admission=True,live_trial_limit=16)
        if manifest.exists():
            m=json.loads(manifest.read_text());counts={t:sum(x['task']==t for x in m['rows']) for t in job['tasks']}
            job['attempt_limit']=max(job.get('attempt_limit',3),max(counts.values())+2)
            for row in m['rows']:
                pid=row.get('pid');stat=Path(f'/proc/{pid}/stat') if pid else None
                alive=stat and stat.exists() and stat.read_text().rsplit(')',1)[1].split()[0]!='Z'
                outcome=Path(row['outcome'])
                if not alive and outcome.exists():
                    o=json.loads(outcome.read_text())
                    if o.get('phase')=='admitted':
                        row['infrastructure_interrupted_round349']=True
                        (outcome.parent/'interrupted_round349.json').write_text(json.dumps(dict(at=time.time(),raw_reward=None,
                            reason='Runtime registry migration interrupted the driver; this is not an official zero.',
                            original_outcome_retained=True),indent=2)+'\n')
            manifest.write_text(json.dumps(m,indent=2)+'\n')
        fail=folder/'rolling_terminal_round347.json'
        if fail.exists() and json.loads(fail.read_text()).get('phase')!='finished':
            fail.rename(folder/f'rolling_terminal_before_registry_recovery_{time.time_ns()}.json')
        changed.append(job['id'])
    plan['runtime_recovery_round349']=dict(at=time.time(),local_registry='/tmp/power_agent_actor_reservations_round348.json',
        completed_grades_preserved=True,only_missing_or_interrupted_trials_retried=True,
        running_trials_adopted_by_pid=True,physical_limit_per_endpoint=8,base_remains_paused=True,
        changed_jobs=changed,interruption_disclosed=True)
    temp=R/'plan.recovery349.tmp';temp.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n');temp.replace(path)
    progress=json.loads((R/'progress.json').read_text());controller=progress['pid']
    # Only the coordinator is restarted; detached trial processes keep running.
    os.kill(controller,signal.SIGTERM)
    os.kill(3750393,signal.SIGCONT)
    (AUDIT/'recovery.json').write_text(json.dumps(dict(at=time.time(),orphan_cleanup=receipts,
        restarted_controller=controller,active_trials_preserved=True,base_paused=True),indent=2)+'\n')


if __name__=='__main__':main()
