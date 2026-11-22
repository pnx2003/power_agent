"""Validate the repaired author stop, then resume the registered full TB2.1 run."""
import json
import os
from pathlib import Path
import subprocess
import time

R = Path('/cpfs01/pnx/power_agent')
Q = R/'artifacts/qwen35_paper_gaps_round579_20261112'
D = R/'artifacts/sentinel_terminal_repair_round582_20261113'
F = Q/'jobs/sentinel_tb_full'
PY = R/'artifacts/clawarena_team_env_round305/bin/python'


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def status(**value):
    p = D/'status.json'
    t = p.with_suffix('.tmp582')
    t.write_text(json.dumps(dict(at=time.time(), **value), indent=2))
    t.replace(p)


def run(tasks, phase):
    job = read(F/'job.json')
    job.update(tasks=tasks, concurrency=12, environment_preparation_limit=12,
               resume_infrastructure_round407=True,
               admission_deadline_epoch579=read(Q/'remote/window.json')['admission_deadline'])
    (F/'job.json').write_text(json.dumps(job, indent=2))
    env = {k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    env.update(PYTHONPATH=str(R)+':/cpfs01/pnx/terminal-bench-2-1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               AGENTBAY_LOG_LEVEL='CRITICAL', LITELLM_LOCAL_MODEL_COST_MAP='True')
    with (F/'dispatch.log').open('ab') as log:
        child = subprocess.Popen([str(PY), str(R/'scripts/process_supervisor_round457.py'),
            '--state', str(F/'supervisor.json'), '--', str(PY),
            str(R/'scripts/run_paper_gap_job_round579.py'), '--job', str(F/'job.json')],
            cwd=R, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    while child.poll() is None:
        scores = read(F/'terminal_scores.json').get('scores', {})
        status(phase=phase, completed=len(scores), planned=89,
               job_supervisor_pid=child.pid, workers=12, physical_endpoint_cap=12)
        time.sleep(10)
    child.wait()
    return child.returncode


def main():
    roster = read(F/'job.json')['seed_tasks']
    if not read(F/'terminal_scores.json').get('scores'):
        run(roster[:1], 'validating_repaired_stop')
        scores = read(F/'terminal_scores.json').get('scores', {})
        if roster[0] not in scores:
            status(phase='validation_failed', completed=0, planned=89)
            return
        (D/'end_to_end_validation.json').write_text(json.dumps(dict(
            at=time.time(), task=roster[0], official_score=scores[roster[0]],
            outcome_directory=str(F/'trials')), indent=2))
    run(roster, 'running_full_roster')
    scores = read(F/'terminal_scores.json').get('scores', {})
    status(phase='complete' if len(scores)==89 else 'pending_remaining',
           completed=len(scores), planned=89)


if __name__ == '__main__':
    main()
