"""Once-only approved next8 public environment preparations, four slots.

No actor/model/verifier calls. An actual failure closes new admission while
already-owned preparations finish their original cleanup. No retry/resume.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/cpfs01/pnx/power_agent')
OUT = ROOT / 'artifacts/tmax_next8_native_preparation_once_round27_20261012'
REVIEW = ROOT / 'artifacts/tmax_next8_native_preparation_review_round27_20261012/preparation_review.json'
PROXIES = ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY')

def utc():
    return datetime.now(timezone.utc).isoformat()

def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}

def main():
    state_path = OUT / 'receipt.json'
    with state_path.open('x') as handle:
        handle.write('{}\n')
    planned = read(REVIEW)['rows']
    state = dict(owner_pid=os.getpid(), phase='running', started_at=utc(), children=[],
        reviewed_plan=str(REVIEW), maximum_parallel_owned_native_preparations=4,
        fixed_original_task_order=[r['task'] for r in planned],
        no_automatic_retry_or_resume=True, failure_closes_new_admission=True,
        model_calls=0,actor_calls=0,verifier_calls=0,hidden_tests_or_rewards_read=False,
        source_selector_gate='Closed: sourceNCE validation52 AUC .462; preparation only',
        admission_paused=False,dollar_cost=None,dollar_cost_reason='Actual cloud invoice unavailable; VM time is retained',
        source_receipt=str(ROOT/'artifacts/tmax_independent_next8_source_round27_20261012.json'))
    owned = {}
    next_index = 0

    def save():
        state['at'] = utc()
        state['unadmitted_tasks'] = [r['task'] for r in planned[next_index:]]
        state_path.write_text(json.dumps(state,indent=2)+'\n')
        costs=[]
        for child in state['children']:
            meta=read(child['preparation_manifest'])
            actual=meta.get('tasks',{}).get(child['task'],{})
            progress=read(child['native_progress'])
            cache=read(child['native_cache_record'])
            child.update(actual_native_stage=actual.get('phase'),
                native_internal_stage=progress.get('phase'),
                vm_session=actual.get('vm_session') or progress.get('vm_session') or cache.get('vm_session'),
                cleanup_complete=actual.get('cleanup_complete',False),
                canaries_passed=actual.get('passed'),
                preparation_complete_including_cleanup=actual.get('preparation_complete_including_cleanup'),
                preparation_error=actual.get('error'),
                cleanup_error=actual.get('cleanup_error'))
            costs.append(dict(task=child['task'], preparation_pid=child.get('pid'),
                vm_session=child['vm_session'], original_resources=child['declared_resources'],
                launched_at=child.get('launched_at'), ended_at=actual.get('ended_at'),
                actual_preparation_elapsed_seconds=actual.get('elapsed_sec'),
                process_elapsed_seconds=child.get('process_elapsed_seconds'),
                cleanup_complete=child['cleanup_complete'],canaries_passed=actual.get('passed'),
                preparation_complete_including_cleanup=actual.get('preparation_complete_including_cleanup'),
                exported_archive_bytes=cache.get('archive_bytes'),
                model_calls=0,actor_calls=0,verifier_calls=0,dollar_cost=None))
        state_path.write_text(json.dumps(state,indent=2)+'\n')
        (OUT/'costs.json').write_text(json.dumps(dict(at=state['at'],rows=costs,
            completed_owned_preparation_seconds=sum(r['actual_preparation_elapsed_seconds'] or 0 for r in costs),
            dollar_cost=None,model_calls=0,actor_calls=0,verifier_calls=0),indent=2)+'\n')

    save()
    while True:
        active=0
        for child in state['children']:
            process,start=owned[child['task']]
            actual=read(child['preparation_manifest']).get('tasks',{}).get(child['task'],{})
            rc=process.poll()
            observed_failure=(actual.get('passed') is False or actual.get('cleanup_error') is not None
                or (rc is not None and (rc!=0 or not actual.get('preparation_complete_including_cleanup'))))
            if observed_failure and not state['admission_paused']:
                state.update(admission_paused=True,admission_paused_at=utc(),
                    admission_pause_task=child['task'],
                    admission_pause_reason=actual.get('error') or actual.get('cleanup_error') or 'Actual preparation/canary/cleanup failed')
            if rc is None:
                active+=1
                child['phase']='owned_live_preparation'
            else:
                child.update(phase='terminal',return_code=rc,
                    process_elapsed_seconds=child.get('process_elapsed_seconds',time.monotonic()-start),
                    passed=bool(rc==0 and actual.get('preparation_complete_including_cleanup')))
        state['active_owned_native_preparations']=active
        save()
        if not state['admission_paused'] and next_index<len(planned) and active<4:
            row=planned[next_index]
            manifest=Path(row['planned_probe_manifest'])
            if manifest.exists():
                state.update(admission_paused=True,admission_pause_task=row['task'],
                    admission_paused_at=utc(),admission_pause_reason='Existing task receipt; duplicate launch refused')
                save();continue
            task=row['task'];label=row['future_argv'][row['future_argv'].index('--run-label')+1]
            log=OUT/(task+'.log')
            child=dict(task=task,declared_resources=row['declared_resources'],route=row['route'],
                original_actor_seconds=row['original_actor_seconds'],original_verifier_seconds=row['original_verifier_seconds'],
                phase='claimed_once',claimed_at=utc(),command=row['future_argv'],log=str(log),
                preparation_manifest=str(manifest),
                native_progress=str(ROOT/'artifacts'/('tmax_env_probe_'+task+'_'+label+'_20261011')/'native_preparation_progress.json'),
                native_cache_record=str(ROOT/'artifacts/tmax_native_next8_environment_cache_round27_20261012'/(task+'.json')))
            state['children'].append(child);save()
            environment=os.environ.copy()
            for key in PROXIES:environment.pop(key,None)
            environment['PYTHONPATH']=str(ROOT)+':/cpfs01/pnx/terminal-bench-2-1'
            environment['LITELLM_LOCAL_MODEL_COST_MAP']='True'
            with log.open('x') as handle:
                process=subprocess.Popen(child['command'],cwd=ROOT,env=environment,
                    stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
            owned[task]=(process,time.monotonic())
            child.update(pid=process.pid,launched_at=utc(),phase='launched')
            next_index+=1;save();continue
        if active==0 and (next_index==len(planned) or state['admission_paused']):
            state.update(phase='paused_after_failure_owned_processes_terminal' if state['admission_paused'] else 'finished',
                ended_at=utc(),all8_completed_and_cleaned=bool(len(state['children'])==8 and all(c.get('passed') for c in state['children'])))
            save();return
        time.sleep(10)

if __name__=='__main__':
    main()
