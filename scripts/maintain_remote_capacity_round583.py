"""Keep relocated supplement jobs running while retaining every valid outcome."""
import json
import os
from pathlib import Path
import subprocess
import time

R = Path('/cpfs01/pnx/power_agent')
Q = R/'artifacts/qwen35_paper_gaps_round579_20261112'
D = R/'artifacts/remote_capacity_round583_20261113'
PY = R/'artifacts/clawarena_team_env_round305/bin/python'


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def alive(pid):
    if not pid:
        return False
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except (FileNotFoundError, ProcessLookupError):
        return False


def main():
    from scripts.queue_paper_gaps_round579 import progress
    D.mkdir(exist_ok=True)
    attempts = {}
    children = {}
    env = {k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    env.update(PYTHONPATH=str(R)+':/cpfs01/pnx/terminal-bench-2-1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               AGENTBAY_LOG_LEVEL='CRITICAL', LITELLM_LOCAL_MODEL_COST_MAP='True')
    managed = {'untyped_error_recovery_tb_full','sentinel_tb_full',
               'shared_phase_parameters_skills_full'}
    while True:
        now = time.time()
        deadline = read(Q/'remote/window.json')['admission_deadline']
        for name, child in list(children.items()):
            if child.poll() is not None:
                child.wait()
                del children[name]
        rows = []
        for item in read(Q/'registration.json')['jobs']:
            if item['lane']!='remote':
                continue
            folder = Path(item['folder'])
            count = progress(item)
            state = read(folder/'supervisor.json')
            active = alive(state.get('supervisor_pid'))
            missing = item['planned']-count
            # Preserve the user's previously declared under-five-missing rule.
            closed = not active and 0 < missing < 5
            repair_busy = item['id']=='sentinel_tb_full' and alive(
                read(R/'artifacts/sentinel_terminal_repair_round582_20261113/supervisor.json').get('supervisor_pid'))
            if (item['id'] in managed and missing>=5 and not active and not repair_busy
                    and now<deadline and attempts.get(item['id'],0)<2):
                job = read(Path(item['spec']))
                job['admission_deadline_epoch579'] = deadline
                if item['benchmark']=='terminalbench':
                    job['tasks'] = job['seed_tasks']
                    offsets = {}
                    for trial in read(folder/'terminal_manifest.json').get('rows',[]):
                        offsets[trial['task']] = offsets.get(trial['task'],0)+1
                    job['unstarted_attempt_offsets'] = offsets
                Path(item['spec']).write_text(json.dumps(job,indent=2))
                with (folder/'dispatch.log').open('ab') as log:
                    child = subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),
                        '--state',str(folder/'supervisor.json'),'--',str(PY),
                        str(R/'scripts/run_paper_gap_job_round579.py'),'--job',item['spec']],
                        cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
                children[item['id']] = child
                attempts[item['id']] = attempts.get(item['id'],0)+1
                active = True
            rows.append(dict(id=item['id'],completed=count,planned=item['planned'],
                active=active,under_five_missing_closed=closed,restarts=attempts.get(item['id'],0)))
        p = D/'status.json'
        t = p.with_suffix('.tmp583')
        t.write_text(json.dumps(dict(at=now,physical_request_cap=12,deadline=deadline,jobs=rows),indent=2))
        t.replace(p)
        if now>=deadline and not children:
            break
        time.sleep(30)


if __name__=='__main__':
    main()
