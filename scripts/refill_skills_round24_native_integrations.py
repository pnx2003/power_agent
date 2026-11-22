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

TASKS = ('setup-fuzzing-py', 'suricata-custom-exfil')
OUTPUT = ROOT/'artifacts/skills_round24_additional_native_integration_once_refills_20261012.json'
IMPORT = 'power_agent.skillsbench_interactive_lifetime_environment:SkillsBenchInteractiveLifetimeArchiveEnvironment'


def flag(name):
    return 'suricata_dnf_integration_refill' if name == 'suricata-custom-exfil' else 'interactive_lifetime_refill'


def proof_path(name):
    return ROOT/'artifacts/skills_suricata_dnf_native_proof_20261012.json' if name == 'suricata-custom-exfil' else ROOT/f'artifacts/skills_{name}_interactive_lifetime_uv_preserved_native_proof_20261012.json'


def proof(name):
    path = proof_path(name)
    return json.loads(path.read_text()) if path.exists() else {}


def eligible(cell):
    if cell['task'] not in TASKS or cell['status'] != 'finished' or alive(cell.get('pid')) or cell.get(flag(cell['task'])):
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
    expected_error = 'apt-get: command not found' if cell['task'] == 'suricata-custom-exfil' else 'container is not running after docker run'
    if error.get('exception_type') != 'AgentBayImagePreflightError' or expected_error not in error.get('exception_message', ''):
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
        target = ROOT/'artifacts'/('v83_skills_round24_native_integration_'+cell['task']+'_source_20261012')
        if not target.exists():
            shutil.copytree(base, target, ignore=shutil.ignore_patterns('__pycache__', '*.log'))
        name = 'power_agent/skillsbench_suricata_dnf_environment.py' if cell['task'] == 'suricata-custom-exfil' else 'power_agent/skillsbench_interactive_lifetime_environment.py'
        shutil.copyfile(ROOT/name, target/name)
        policies = list((base/'power_agent').glob('*.py'))
        assert all(p.read_bytes() == (target/'power_agent'/p.name).read_bytes() for p in policies)
        assert (base/'compiled_skillsbench_experience.json').read_bytes() == (target/'compiled_skillsbench_experience.json').read_bytes()
        original = json.loads(Path(cell['config']).read_text())
        config = json.loads(json.dumps(original))
        job_name = original['job_name']+('-dnf-integration-refill1' if cell['task'] == 'suricata-custom-exfil' else '-interactive-lifetime-refill1')
        config['job_name'] = job_name
        config['agents'][0]['concurrency_group'] = job_name
        config['environment']['import_path'] = 'power_agent.skillsbench_suricata_dnf_environment:SkillsBenchSuricataDNFArchiveEnvironment' if cell['task'] == 'suricata-custom-exfil' else IMPORT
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
                reason=('Original DNF-based image hit apt-get-not-found before actor; task-only native DNF Harbor tools, original7.0.11/publicfixtures/TmuxSession and cleanup proof passed.' if cell['task'] == 'suricata-custom-exfil' else 'Original short-lived CMD exited before actor; native unchanged publicfixtures/Python/clang/originaluv0.9.22 and interactive Harbor lifetime proof passed then cleanup completed.'))
            cell.setdefault('previous_suricata_dnf_integration_attempts' if cell['task'] == 'suricata-custom-exfil' else 'previous_interactive_lifetime_attempts', []).append(old)
            cell.update(status='prepared', pid=None, config=str(config_path), job=str(job),
                log=str(ROOT/'logs'/(plan['job_name']+'.log')), source_snapshot=plan['source_snapshot'])
            cell[flag(cell['task'])] = 1
            updated.append(dict(task=cell['task'], host=cell['host'], original_attempt=old,
                source_snapshot=plan['source_snapshot'], policy_files_byte_equal=plan['policy_files_byte_equal'],
                config=str(config_path), native_proof=str(proof_path(cell['task']))))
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
        environment_difference='Setup only: Harbor interactive bash CMD, original uv0.9.22 preserved; Suricata only: DNF minimum required Harbor tools instead of apt, original sleep CMD and uv preserved. Original image config and officialtests unchanged.',
        native_success_and_cleanup_gate_required=True)
    OUTPUT.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ('at', 'old_parent', 'new_parent', 'live_actors_stopped')}), flush=True)


if __name__ == '__main__':
    main()
