"""Once-only original zero-actor CMD integration refills after native cleanup."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from dotenv import load_dotenv
from harbor.models.job.config import JobConfig
from scripts.analyze_v68_results import result_metadata
from scripts.run_v83_skillsbench import ROOT, MANIFEST, SOURCE, save
from scripts.run_tb21_v79_sampling import alive

TASKS = ('parallel-tfidf-search', 'setup-fuzzing-py')
OUTPUT = ROOT/'artifacts/skills_round24_interactive_lifetime_once_refills_20261012.json'
IMPORT = 'power_agent.skillsbench_interactive_lifetime_environment:SkillsBenchInteractiveLifetimeArchiveEnvironment'


def proof(name):
    suffix = 'interactive_lifetime_uv_preserved' if name == 'setup-fuzzing-py' else 'interactive_lifetime'
    path = ROOT/f'artifacts/skills_{name}_{suffix}_native_proof_20261012.json'
    return json.loads(path.read_text()) if path.exists() else {}


def eligible(cell):
    if cell['task'] not in TASKS or cell['status'] != 'finished' or alive(cell.get('pid')) or cell.get('interactive_lifetime_refill'):
        return None
    evidence = proof(cell['task'])
    if not evidence.get('passed') or not evidence.get('cleanup_complete'):
        return None
    paths = list(Path(cell['job']).glob('*/result.json'))
    if len(paths) != 1:
        return None
    result = result_metadata(paths[0])
    error = result.get('exception') or {}
    if result['reward'] is not None or result['agent_execution'] is not None or result['n_input_tokens'] or result['n_output_tokens']:
        return None
    if error.get('exception_type') != 'AgentBayImagePreflightError' or 'container is not running after docker run' not in error.get('exception_message', ''):
        return None
    return paths[0], result


def main():
    # Two native proofs run sequentially, so at most one new preparation joins
    # the already-live Lean control. Batch the eligible original cells once.
    deadline = time.monotonic()+7200
    while not all(proof(name).get('phase') in ('completed', 'native_proof_failed') and
                  proof(name).get('cleanup_complete') for name in TASKS):
        if time.monotonic() > deadline:
            print('LIFETIME_NATIVE_OBSERVATION_EXPIRED_NO_REFILL', flush=True)
            return
        time.sleep(30)
    # The existing original Lean waiter can reload this same parent manifest.
    # Let that already-live one-shot owner finish naturally before this batch;
    # neither controller nor any actor is interrupted to gain a queue slot.
    while alive(734845, b'scripts.refill_skills_lean_public_dependency'):
        if time.monotonic() > deadline:
            print('OTHER_REFILL_OWNER_STILL_LIVE_NO_MANIFEST_MUTATION', flush=True)
            return
        time.sleep(30)
    manifest = json.loads(MANIFEST.read_text())
    plans = []
    for cell in manifest['cells']:
        matched = eligible(cell)
        if matched is None:
            continue
        base = Path(cell.get('source_snapshot', str(SOURCE)))
        target = ROOT/'artifacts'/('v83_skills_interactive_lifetime_'+cell['task']+'_source_20261012')
        if not target.exists():
            shutil.copytree(base, target, ignore=shutil.ignore_patterns('__pycache__', '*.log'))
        name = 'power_agent/skillsbench_interactive_lifetime_environment.py'
        shutil.copyfile(ROOT/name, target/name)
        policies = list((base/'power_agent').glob('*.py'))
        assert all(p.read_bytes() == (target/'power_agent'/p.name).read_bytes() for p in policies)
        assert (base/'compiled_skillsbench_experience.json').read_bytes() == (target/'compiled_skillsbench_experience.json').read_bytes()
        original = json.loads(Path(cell['config']).read_text())
        config = json.loads(json.dumps(original))
        job_name = original['job_name']+'-interactive-lifetime-refill1'
        config['job_name'] = job_name
        config['agents'][0]['concurrency_group'] = job_name
        config['environment']['import_path'] = IMPORT
        JobConfig.model_validate(config)
        plans.append(dict(task=cell['task'], config=config, job_name=job_name,
                          source_snapshot=str(target), policy_files_byte_equal=len(policies)))
    if not plans:
        print('NO_ELIGIBLE_ONCE_LIFETIME_REFILLS', flush=True)
        return
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy'):
        os.environ.pop(key, None)
    old_parent = manifest['scheduler_pid']
    if alive(old_parent, b'scripts.run_v83_skillsbench'):
        os.kill(old_parent, signal.SIGTERM)
        while alive(old_parent, b'scripts.run_v83_skillsbench'):
            time.sleep(.1)
    manifest = json.loads(MANIFEST.read_text())
    updated = []
    try:
        for plan in plans:
            cell = next(c for c in manifest['cells'] if c['task'] == plan['task'])
            matched = eligible(cell)
            assert matched is not None
            path, result = matched
            job = ROOT/'jobs'/plan['job_name']
            assert not job.exists()
            config_path = ROOT/'artifacts'/(plan['job_name']+'.json')
            config_path.write_text(json.dumps(plan['config'], indent=2)+'\n')
            old = {k: cell[k] for k in ('host', 'config', 'job', 'log', 'pid')}
            old.update(result_path=str(path), raw_reward=result['reward'], actor_execution=result['agent_execution'],
                usage={k: result[k] for k in ('n_input_tokens', 'n_output_tokens', 'n_cache_tokens')},
                reason='Original short-lived image CMD exited before actor; original no-ENTRYPOINT image/native fixture and tool proof passed after interactive harness command suffix, then VM cleanup completed.')
            cell.setdefault('previous_interactive_lifetime_attempts', []).append(old)
            cell.update(status='prepared', pid=None, config=str(config_path), job=str(job),
                log=str(ROOT/'logs'/(plan['job_name']+'.log')), interactive_lifetime_refill=1,
                source_snapshot=plan['source_snapshot'])
            updated.append(dict(task=cell['task'], host=cell['host'], original_attempt=old,
                source_snapshot=plan['source_snapshot'], policy_files_byte_equal=plan['policy_files_byte_equal'],
                config=str(config_path), native_proof=str(ROOT/f'artifacts/skills_{cell["task"]}_{"interactive_lifetime_uv_preserved" if cell["task"] == "setup-fuzzing-py" else "interactive_lifetime"}_native_proof_20261012.json')))
        save(manifest)
    finally:
        with (ROOT/'logs/v83_skillsbench_scheduler_20261011.log').open('ab') as out:
            child = subprocess.Popen([sys.executable, '-m', 'scripts.run_v83_skillsbench', '--schedule'], cwd=ROOT,
                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        current = json.loads(MANIFEST.read_text())
        current['scheduler_pid'] = child.pid
        save(current)
    report = dict(at=datetime.now(timezone.utc).isoformat(), original_tasks=87, once_refill_tasks=updated,
        old_parent=old_parent, new_parent=child.pid, live_actors_stopped=False, new_baseline_trials=0,
        actor_model_seed_guide_caps_official_timeouts_task_tests_unchanged=True,
        original_image_rootfs_and_ENTRYPOINT_preserved=True,
        environment_difference='Task two only: original docker run -d -it appends /bin/bash instead of short-lived image CMD. Image config unchanged.',
        native_success_and_cleanup_gate_required=True)
    OUTPUT.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ('at', 'old_parent', 'new_parent', 'live_actors_stopped')}), flush=True)


if __name__ == '__main__':
    main()
