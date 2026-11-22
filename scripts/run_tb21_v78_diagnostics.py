"""Matched budget envelopes for base, guide, MH and public feedback cells."""

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess

from harbor.job import Job
from harbor.models.job.config import JobConfig
from scripts.run_tb21_v77_experience_token_power import build_config as build_v77

ROOT = Path('/cpfs01/pnx/power_agent')
ARMS = ('base', 'guide', 'mh', 'feedback')
TASKS = ['bn-fit-modify', 'portfolio-optimization', 'count-dataset-tokens',
         'nginx-request-logging', 'financial-document-processor',
         'sqlite-with-gcov', 'query-optimize', 'filter-js-from-html']
MANIFEST = ROOT/'artifacts/v78_diagnostics_launch_20261006.json'


def build_config(arm, host=145, seed=202610780, index_path=None, tasks=None):
    if arm not in ARMS:
        raise ValueError('unknown arm')
    raw = build_v77(1.5, tasks or TASKS, 1, f'http://109.22.128.{host}:18600/v1').model_dump(mode='json')
    name = f'tb21-v78-{arm}-seed{seed}-remote{host}-pilot8-20261006'
    raw['job_name'] = name
    # Same retry policy across cells; count infrastructure retry tokens separately.
    raw['retry']['max_retries'] = 1
    agent = raw['agents'][0]
    agent.update(name=f'v78-{arm}', import_path='power_agent.diagnostic_experience_power:DiagnosticExperiencePower',
                 concurrency_group=name, override_timeout_sec=3900)
    k = agent['kwargs']
    alpha = 1.5 if arm == 'mh' else 1.
    k.update(diagnostic_arm=arm, fixed_alpha=alpha, experience_beta=alpha,
             sampling_seed=seed, mcmc_steps=2, total_token_limit=65536,
             repeated_action_limit=8, public_review_limit=2, public_review_max_tokens=2048,
             sampling_budget_sec=3600, sampling_boundary_reserve_sec=180,
             max_turns=80, proposal_token_multiplier=1., proposal_token_limit=32768,
             proposal_timeout_sec=180, proposal_budget_fraction=.3,
             exact_continue_after_proposal_timeout=True,
             exact_repetition_tail_tokens=256, exact_reject_capped_proposals=True,
             # Do not stop terminal MH in this cell: isolate v77's original selection rule.
             exact_stop_search_on_terminal=False)
    k['llm_kwargs'].update(max_tokens=16384, request_timeout_sec=180)
    if index_path:
        k['experience_index_path'] = str(index_path)
    return JobConfig.model_validate(raw)


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    snapshot = ROOT/'artifacts/v78_source_20261006'
    snapshot.mkdir(parents=True, exist_ok=True)
    for directory in ('power_agent', 'scripts'):
        shutil.copytree(ROOT/directory, snapshot/directory, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    memory = snapshot/'compiled_training_experience.json'
    shutil.copyfile(ROOT/'artifacts/v77_launch_source_20261005/compiled_training_experience.json', memory)
    cells = []
    for i, host in enumerate((145, 152)):
        for arm in ARMS:
            config = build_config(arm, host, 202610780+i, memory)
            path = ROOT/'artifacts'/f'v78_{arm}_remote{host}_config_20261006.json'
            path.write_text(config.model_dump_json(indent=2)+'\n')
            cells.append(dict(arm=arm, host=host, seed=202610780+i, config=str(path),
                job=str(ROOT/'jobs'/config.job_name),
                log=str(ROOT/'logs'/f'{config.job_name}.log'), pid=None))
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(), cells=cells,
        tasks=TASKS, source_snapshot=str(snapshot), memory=str(memory),
        total_trials=64, trials_per_arm=16, concurrency_per_host=4,
        total_token_limit_per_attempt=65536, time_limit_per_attempt_sec=3600,
        semantics='same task/seed, shared backend, equal maximum budget; measure actual costs',
        development_diagnostic=True, full_suite_claim=False,
        feedback_method='state-conditioned grounded lessons plus public completion review, no action-value/JitRL claim',
        legacy_v77_processes_unchanged=True, status='prepared')
    MANIFEST.write_text(json.dumps(manifest, indent=2)+'\n')
    return manifest


def launch():
    manifest = prepare()
    script = ROOT/'scripts/run_tb21_v78_diagnostics.sh'
    for cell in manifest['cells']:
        if cell['pid'] or Path(cell['job']).exists():
            continue  # Never launch a second copy of a recorded/existing cell.
        Path(cell['log']).parent.mkdir(exist_ok=True)
        env = dict(os.environ, V78_SOURCE_SNAPSHOT=manifest['source_snapshot'])
        with Path(cell['log']).open('ab') as stream:
            process = subprocess.Popen(['bash', str(script), '--config-plan', cell['config'], '--run'],
                cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=stream,
                stderr=subprocess.STDOUT, start_new_session=True)
        cell['pid'] = process.pid
        cell['launched_at'] = datetime.now(timezone.utc).isoformat()
        # Save every successful spawn so interrupted launches can resume safely.
        MANIFEST.write_text(json.dumps(manifest, indent=2)+'\n')
    manifest['status'] = 'launched'
    MANIFEST.write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2), flush=True)


def launch_feedback_repair():
    manifest = json.loads(MANIFEST.read_text())
    repairs = manifest.setdefault('feedback_repairs', [])
    if repairs and all(cell.get('pid') for cell in repairs):
        print(json.dumps(repairs, indent=2), flush=True)
        return
    source = ROOT/'artifacts/v78_feedback_repair_source_20261006'
    source.mkdir(parents=True, exist_ok=True)
    for directory in ('power_agent', 'scripts'):
        shutil.copytree(ROOT/directory, source/directory, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    memory = source/'compiled_training_experience.json'
    shutil.copyfile(manifest['memory'], memory)
    for i, host in enumerate((145, 152)):
        seed = 202610780+i
        config = build_config('feedback', host, seed, memory)
        name = f'tb21-v78-feedback-pubreplayfix-seed{seed}-remote{host}-pilot8-20261006'
        config.job_name = name
        config.agents[0].name = f'v78-feedback-pubreplayfix-{host}'
        config.agents[0].concurrency_group = name
        path = ROOT/'artifacts'/f'v78_feedback_pubreplayfix_remote{host}_config_20261006.json'
        path.write_text(config.model_dump_json(indent=2)+'\n')
        cell = next((item for item in repairs if item['host']==host), None)
        if cell is None:
            cell = dict(arm='feedback', host=host, seed=seed, config=str(path),
                job=str(ROOT/'jobs'/name), log=str(ROOT/'logs'/f'{name}.log'),
                pid=None, repair_run=True, source_snapshot=str(source))
            repairs.append(cell)
        with Path(cell['log']).open('ab') as stream:
            process = subprocess.Popen(['bash', str(ROOT/'scripts/run_tb21_v78_diagnostics.sh'),
                '--config-plan', str(path), '--run'], cwd=ROOT,
                env=dict(os.environ, V78_SOURCE_SNAPSHOT=str(source)), stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        cell['pid'] = process.pid
        cell['launched_at'] = datetime.now(timezone.utc).isoformat()
        MANIFEST.write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(repairs, indent=2), flush=True)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--repair-feedback', action='store_true')
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--config-plan')
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if args.probe:
        from scripts.probe_v78_diagnostics import main as probe_main
        await probe_main()
    elif args.repair_feedback:
        launch_feedback_repair()
    elif args.launch:
        launch()
    elif args.config_plan:
        config = JobConfig.model_validate_json(Path(args.config_plan).read_text())
        print(json.dumps(dict(job=config.job_name, launched=args.run)), flush=True)
        if args.run:
            job = await Job.create(config)
            await job.run()
    else:
        print(json.dumps(prepare(), indent=2), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
