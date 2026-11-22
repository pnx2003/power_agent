"""Finish declared FCD/Base runs, then resume one existing ablation seed per benchmark."""
import json
import os
from pathlib import Path
import subprocess
import time

R = Path('/cpfs01/pnx/power_agent')
P = R / 'artifacts/qwen35_evidence_priority_round593_20261114'
D = P / 'primary_first_20261116'
PY = R / 'artifacts/clawarena_team_env_round305/bin/python'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def alive(pid):
    path = Path(f'/proc/{pid}/stat')
    return path.exists() and path.read_text().rsplit(')', 1)[1].split()[0] != 'Z'


def main():
    from scripts.assess_automation_tuning_round493 import outcomes
    from scripts.queue_paper_gaps_round579 import progress
    from scripts import queue_evidence_round593 as queue

    registration = read(D / 'primary_registration.json')
    env = {k: v for k, v in os.environ.items() if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy')}
    env.update(PYTHONPATH=str(R) + ':/cpfs01/pnx/terminal-bench-2-1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', AGENTBAY_LOG_LEVEL='CRITICAL', LITELLM_LOCAL_MODEL_COST_MAP='True')
    starts = {}
    while True:
        rows = []
        for job in registration['jobs']:
            folder = Path(job['folder'])
            n = len(outcomes(folder)) if job['benchmark'] == 'automationbench' else progress(job)
            state = read(folder / 'supervisor.json')
            running = alive(state.get('supervisor_pid', 0))
            if n < job['planned'] and not running and starts.get(job['id'], 0) < 1:
                with (folder / 'dispatch.log').open('ab') as log:
                    subprocess.Popen([str(PY), str(R / 'scripts/process_supervisor_round457.py'), '--state', str(folder / 'supervisor.json'), '--', str(PY), str(R / 'scripts/run_priority_job_round593.py'), '--job', job['spec']], cwd=R, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
                starts[job['id']] = starts.get(job['id'], 0) + 1
                running = True
            rows.append(dict(id=job['id'], completed=n, planned=job['planned'], running=running))
        (D / 'status.json').write_text(json.dumps(dict(at=time.time(), phase='primary_first', jobs=rows, completed=sum(j['completed'] for j in rows), planned=sum(j['planned'] for j in rows)), indent=2))
        if all(j['completed'] >= j['planned'] for j in rows):
            break
        time.sleep(30)

    policy = read(D / 'policy.json')
    # Select TB only after every active main seed has a full task roster.
    tb = [j for j in registration['jobs'] if j['benchmark'] == 'terminalbench' and j['arm'] == 'fcd']
    tb_scores = {str(j['seed']): sum(read(Path(j['folder']) / 'terminal_scores.json')['scores'].values()) / j['planned'] for j in tb}
    selected = min(tb_scores, key=lambda seed: (tb_scores[seed], int(seed)))
    policy['selected_ablation_seeds']['tb21'] = int(selected)
    policy['tb_completed_seed_scores'] = tb_scores
    (D / 'policy.json').write_text(json.dumps(policy, indent=2))
    jobs = read(D / 'ablation_registration.json')['jobs']
    for arm in ['no_loop', 'no_error_trigger', 'no_adaptive', 'temperature_only', 'presence_only']:
        source = P / f'remaining_bench_controls609/jobs/tb_{arm}_s0_round609'
        folder = source if int(selected) == 0 else D / 'jobs' / f'tb_{arm}_s{selected}_round613'
        if folder != source:
            spec = read(source / 'job.json')
            def relocate(value):
                if isinstance(value, str):
                    return value.replace(str(source), str(folder))
                if isinstance(value, list):
                    return [relocate(v) for v in value]
                if isinstance(value, dict):
                    return {k: relocate(v) for k, v in value.items()}
                return value
            spec = relocate(spec)
            spec.update(id=folder.name, seed=int(selected), folder=str(folder), prior_sources=[], reused={})
            spec.pop('unstarted_attempt_offsets', None)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / 'job.json').write_text(json.dumps(spec, indent=2))
        jobs.append(dict(id=folder.name, folder=str(folder), spec=str(folder / 'job.json'), benchmark='terminalbench', planned=89, priority=1))
    for job in jobs:
        pause = Path(job['folder']) / 'pause_experiment612.json'
        pause.unlink(missing_ok=True)
    (D / 'registration.json').write_text(json.dumps(dict(jobs=jobs), indent=2))
    queue.D = D
    queue.main()


if __name__ == '__main__':
    main()
