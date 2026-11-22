"""Launch matched experience arms on the two authorized inference servers."""

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess

from scripts.run_tb21_v77_experience_token_power import build_config, INDEX, PILOT


ROOT = Path('/cpfs01/pnx/power_agent')
PYTHON = '/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'


def launch():
    memories = json.loads((ROOT/INDEX).read_text())
    tasks = sorted(p.parent.name for p in Path('/cpfs01/pnx/terminal-bench-2-1/tasks').glob('*/instruction.md'))
    assert {r['task'] for r in memories['records']} == set(tasks) and len(tasks)==89
    native = json.loads((ROOT/'artifacts/v77_native_probes_20261005.json').read_text())
    assert len(native['probes'])==2 and all(r['aligned'] and r['target_identity_verified'] for r in native['probes'])
    assert '79 passed' in (ROOT/'artifacts/v77_experience_tests_20261005.log').read_text()
    stop_file = ROOT/'artifacts/v77_full89.stop'
    assert not stop_file.exists()
    manifest_file = ROOT/'artifacts/v77_full89_launch_20261005.json'
    assert not manifest_file.exists(), 'already launched; inspect existing manifest instead of duplicating'
    snapshot = ROOT/'artifacts/v77_launch_source_20261005'
    snapshot.mkdir(exist_ok=True)
    for file in ['power_agent/experience_token_power.py', 'power_agent/compiled_training_experience.py',
                 'power_agent/factorial_artifact_mcmc_power.py', 'power_agent/incremental_mcmc_power_smc.py',
                 'scripts/run_tb21_v77_experience_token_power.py', 'scripts/queue_v77_experience_full.py',
                 'scripts/compile_training_experiences.py']:
        destination = snapshot/file
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/file, destination)
    frozen_index = snapshot/'compiled_training_experience.json'
    shutil.copyfile(ROOT/INDEX, frozen_index)
    previous = json.loads((ROOT/'artifacts/v75_full89_launch_20261004.json').read_text())
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(),
        version='2026.10.05.3-v77', method='training-experience density-ratio token auxiliary-cut MH',
        full_tasks=tasks, tasks_per_arm=89, pilot_tasks=PILOT, pilot_concurrency=4,
        full_concurrency=8, alpha=1.5, proposal_temperature=1., mcmc_steps=2,
        proposal_token_multiplier=3., proposal_token_limit=240000,
        budget_denominator='actual_incumbent_generated_tokens, not counterfactual full2 cost',
        baseline='/cpfs01/pnx/terminal-bench-2-1/jobs/tb-2-1-qwen-full2',
        baseline_rerun=False, frozen_training_memory=str(frozen_index),
        tasks_with_grounded_memory=sum(bool(r['guide']) for r in memories['records']),
        stop_file=str(stop_file), source_backup=str(snapshot),
        schedule='pilot8 at c4 beside v75 c8; remaining81 c8 after pilot and prior v75 exit',
        remaining_accuracy_gate=False, benchmark_reward_used_online=False, arms=[])
    for host, beta in [(145,1.5),(152,.75)]:
        old = next(r for r in previous['arms'] if r['host']==host)
        state_old = json.loads(Path(old['queue_state']).read_text())
        stages = []
        for kind, subset, concurrency in [('pilot',PILOT,4),
                                           ('remaining',sorted(set(tasks)-set(PILOT)),8)]:
            name = f'tb21-v77-experience-token-a15-b{beta:g}-T1-{kind}{len(subset)}-remote{host}-c{concurrency}-20261005'
            config = build_config(beta, subset, concurrency, f'http://109.22.128.{host}:18600/v1', name)
            config.agents[0].kwargs['experience_index_path'] = str(frozen_index)
            config_file = ROOT/f'artifacts/v77_{kind}_remote{host}_config_20261005.json'
            config_file.write_text(config.model_dump_json(indent=2)+'\n')
            stages.append(dict(kind=kind, tasks=len(subset), config=str(config_file),
                job=str(ROOT/'jobs'/name), log=str(ROOT/'logs'/f'{name}.log'), concurrency=concurrency))
        plan = dict(root=str(ROOT), runner=str(ROOT/'scripts/run_tb21_v77_experience_token_power.sh'),
            previous_job=old['remaining_job'], previous_pid=state_old['remaining_pid'],
            stop_file=str(stop_file), stages=stages,
            state_file=str(ROOT/f'artifacts/v77_remote{host}_queue_state_20261005.json'))
        plan_file = ROOT/f'artifacts/v77_remote{host}_queue_plan_20261005.json'
        plan_file.write_text(json.dumps(plan,indent=2)+'\n')
        log = ROOT/f'logs/v77_remote{host}_queue_20261005.log'
        with log.open('ab') as output:
            child = subprocess.Popen([PYTHON,'-m','scripts.queue_v77_experience_full','--plan',str(plan_file)],
                cwd=ROOT, start_new_session=True, stdin=subprocess.DEVNULL,
                stdout=output, stderr=subprocess.STDOUT)
        manifest['arms'].append(dict(host=host,beta=beta,queue_pid=child.pid,
            queue_plan=str(plan_file),queue_state=plan['state_file'],queue_log=str(log),stages=stages))
    manifest_file.write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(manifest=str(manifest_file),grounded_tasks=manifest['tasks_with_grounded_memory'],
        arms=[dict(host=r['host'],beta=r['beta'],queue_pid=r['queue_pid']) for r in manifest['arms']]),indent=2))


if __name__=='__main__':
    launch()
