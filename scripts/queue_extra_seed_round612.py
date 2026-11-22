"""Run one predeclared extra seed after all current primary repeats complete."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

R = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(R))
P = R / 'artifacts/qwen35_evidence_priority_round593_20261114'
D = P / 'extra_seed612'
SEED = 2026

TEMPLATES = [
    ('skills_fcd', 'skills_seed111_full599/jobs/skills_fcd_s111_round599', 'skillsbench', 81),
    ('skills_base', 'skills_seed111_full599/jobs/skills_base_s111_round599', 'skillsbench', 81),
    ('claw_fcd', 'claw_final_repeat596/jobs/claw_fcd_s111_round596', 'clawarena_audio', 40),
    ('claw_base', 'claw_base597/jobs/claw_base_s333_round597', 'clawarena_audio', 40),
    ('auto_fcd', 'jobs/auto_fcd_s333', 'automationbench', 600),
    ('auto_base', 'remaining_bench_controls609/jobs/auto_base_s333_round609', 'automationbench', 600),
    ('tb_fcd', 'remaining_bench_controls609/jobs/tb_fcd_s333_round609', 'terminalbench', 89),
    ('tb_base', 'remaining_bench_controls609/jobs/tb_base_s333_round609', 'terminalbench', 89),
]

def prepare():
    D.mkdir(exist_ok=True)
    if (D / 'registration.json').exists():
        return json.loads((D / 'registration.json').read_text())
    rows = []
    for i, (name, relative, benchmark, count) in enumerate(TEMPLATES):
        source = P / relative / 'job.json'
        job = json.loads(source.read_text())
        old = job['folder']
        folder = D / 'jobs' / (name + '_s2026_round612')
        def relocate(v):
            if isinstance(v, str):
                return v.replace(old, str(folder))
            if isinstance(v, list):
                return [relocate(x) for x in v]
            if isinstance(v, dict):
                return {k: relocate(x) for k, x in v.items()}
            return v
        job = relocate(copy.deepcopy(job))
        job.update(id=folder.name, seed=SEED, folder=str(folder), port=9550+i,
                   prior_sources=[], reused={}, concurrency=12, live_trial_limit=12,
                   per_backend_live_trial_limit=12, environment_preparation_limit=8,
                   priority=0, extra_seed612=True)
        for key in ['unstarted_attempt_offsets', 'historical_reproduction599', 'bootstrap_transport_repair611']:
            job.pop(key, None)
        folder.mkdir(parents=True, exist_ok=True)
        spec = folder / 'job.json'
        spec.write_text(json.dumps(job, indent=2))
        rows.append(dict(id=folder.name, benchmark=benchmark, folder=str(folder),
                         spec=str(spec), seed=SEED, priority=0, planned=count,
                         configuration_source=str(source)))
    registration = dict(seed=SEED, jobs=rows, declared_at=time.time(),
                        launch_condition='All current FCD/Base repeats on all four benchmarks complete',
                        planned=sum(x['planned'] for x in rows),
                        protocol='Same method configurations and budgets; keep every outcome; no additional ablations.')
    (D / 'registration.json').write_text(json.dumps(registration, indent=2))
    if not (D / 'pool').exists():
        (D / 'pool').symlink_to(P / 'pool', target_is_directory=True)
    return registration

def pending_primary():
    acceptance = json.loads((P / 'paired_controls608/acceptance.json').read_text())
    refresh_path = P / 'tb_seed_refresh_20261116/registration.json'
    refresh = json.loads(refresh_path.read_text()) if refresh_path.exists() else {}
    pending = []
    for name in ['skills', 'claw', 'automation', 'tb21']:
        for seed, row in acceptance['benchmarks'][name]['seeds'].items():
            if name == 'tb21' and int(seed) in refresh.get('paused_tb_seeds', []):
                continue
            base = row['controls']['base']
            planned = base['planned']
            if row['fcd_completed'] < planned or base['common'] < planned:
                pending.append(dict(benchmark=name, seed=seed, fcd=row['fcd_completed'],
                                    paired_with_base=base['common'], planned=planned))
    for seed in refresh.get('seeds', []):
        values = {}
        for arm in ['fcd', 'base']:
            job = next(j for j in refresh['jobs'] if j['seed'] == seed and j['arm'] == arm)
            path = Path(job['folder']) / 'terminal_scores.json'
            values[arm] = json.loads(path.read_text()).get('scores', {}) if path.exists() else {}
        common = len(values['fcd'].keys() & values['base'].keys())
        if common < job['planned']:
            pending.append(dict(benchmark='tb21', seed=str(seed), fcd=len(values['fcd']),
                                paired_with_base=common, planned=job['planned']))
    return pending

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    registration = prepare()
    if args.prepare:
        print(json.dumps(dict(seed=SEED, jobs=len(registration['jobs']), planned=registration['planned'])))
        return
    while True:
        pending = pending_primary()
        (D / 'wait_status.json').write_text(json.dumps(dict(at=time.time(), phase='waiting_for_primary' if pending else 'launching',
                                                           seed=SEED, pending_primary=pending), indent=2))
        if not pending:
            break
        time.sleep(60)
    from scripts import queue_evidence_round593 as queue
    queue.D = D
    queue.main()

if __name__ == '__main__':
    main()
