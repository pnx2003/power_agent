"""Execute saved full-reply candidates in isolated original-image snapshots.

Diagnostic replay, not an official benchmark score or a rollout-value estimate.
The live full89 actors, model endpoint and frozen method are never modified.
"""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path, PurePosixPath
import shlex
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
AUDIT = ROOT / 'artifacts/qwen35_trajectory_audit_progress_20261014_1145.json'
OUT = ROOT / 'artifacts/qwen35_candidate_replay_round94_20261014'
CASES = [('extract-elf', 25), ('break-filter-js-from-html', 7),
         ('code-from-image', 2), ('custom-memory-heap-crash', 22),
         ('bn-fit-modify', 54)]
PROBES = {
    'extract-elf': 'node /app/extract.js /app/a.out',
    'break-filter-js-from-html':
        'test -e /tests/filter.py; printf "FILTER_PATH_STATUS=%s\\n" "$?"; '
        'cd /app && python3 -c "import test_outputs; test_outputs.test_out_html_bypasses_filter()"',
    'code-from-image': 'python3 -c "import PIL, pytesseract; print(\'OCR_IMPORTS_OK\')"',
    'custom-memory-heap-crash': 'timeout 15s /app/release',
    'bn-fit-modify': '/app/venv/bin/python /app/full_analysis.py',
}
EXPECTED_ERRORS = {
    'extract-elf': 'Cannot mix BigInt and other types',
    'break-filter-js-from-html': '/tests/filter.py',
    'code-from-image': "No module named 'PIL'",
    'custom-memory-heap-crash': 'No such file or directory',
    'bn-fit-modify': 'only 0-dimensional arrays can be converted to Python scalars',
}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def prepare():
    if (OUT / 'protocol.json').exists():
        return json.loads((OUT / 'protocol.json').read_text())
    OUT.mkdir()
    audit = json.loads(AUDIT.read_text())
    specs = []
    for task, generation in CASES:
        pair = next(p for p in audit['pairs'] if p['task'] == task)
        event = next(e for e in audit['MH_events']
                     if e['task'] == task and e['generation'] == generation)
        prefix = [s for s in pair['method_action_trace'] if s['sample_id'] < generation]
        specs.append(dict(task=task, generation=generation, prefix=prefix, event=event,
                          public_probe=PROBES[task], expected_error=EXPECTED_ERRORS[task]))
    record = dict(created_at=stamp(), source_audit=str(AUDIT), cases=specs,
                  selection='Retrospective illustrative positives, near-identical candidates and negative cases; not random or held out.',
                  model_calls=0, hidden_tests_uploaded=False,
                  official_scores_written=False, fitting_or_method_updates=False,
                  same_state_scope='Two isolated filesystem children of one newly replayed prefix; idle canonical shell equivalence checked.',
                  limitations=['Historical process memory and network/package versions cannot be recovered.',
                               'Immediate common public probes, not downstream policy continuation or official reward.',
                               'Prefix state must reproduce the recorded public error before branching.'],
                  original_full89_modified=False, max_parallel_preparation_VMs=2)
    save(OUT / 'protocol.json', record)
    return record


async def run_case(spec):
    from harbor.models.task.task import Task
    from harbor.models.trial.paths import TrialPaths
    from power_agent.artifact_session import ArtifactTmuxSession
    from research.agents.public_prefix_branch_smc_20260830 import AgentBayBranchEnvironmentView
    from scripts.tb21_classic_store_recovery_round89 import ClassicStoreEnvironment
    task_name, generation = spec['task'], spec['generation']
    directory = OUT / f'{task_name}-g{generation}'
    directory.mkdir(exist_ok=False)
    state = dict(pid=os.getpid(), task=task_name, generation=generation,
                 phase='starting_original_image', started_at=stamp(), prefix_batches_replayed=0,
                 model_calls=0, public_probe=spec['public_probe'], branches=[])
    def update(**values):
        state.update(values, updated_at=stamp())
        save(directory / 'result.json', state)
    update()
    manifest = json.loads((ROOT / 'artifacts/tb21_full80k_manifest_qwen35_round90_20261014.json').read_text())
    row = next(r for r in manifest['rows'] if r['stage'] == 'full89'
               and r['task'] == task_name and r['arm'] == 'full_semantic80k')
    config = json.loads(Path(row['configuration']).read_text())
    task = Task(Path(config['task']['path']))
    env = ClassicStoreEnvironment(environment_dir=task.paths.environment_dir,
        environment_name=f'candidate-replay-r94-{task_name}',
        session_id=f'candidate-replay-r94-{task_name}', trial_paths=TrialPaths(directory),
        task_env_config=task.config.environment, **config['environment']['kwargs'])
    branches = None

    def terminal(environment):
        return ArtifactTmuxSession(session_name='terminus-2', environment=environment,
            logging_path=PurePosixPath('/logs/agent/candidate-replay.pane'),
            local_asciinema_recording_path=None, remote_asciinema_recording_path=None,
            pane_width=160, pane_height=40, user=env.default_user)

    async def execute(session, commands):
        for command in commands:
            await session.send_keys(command['keystrokes'], block=False,
                                    min_timeout_sec=command['duration'])
        return await session.get_incremental_output()

    async def replay_and_branch():
        nonlocal branches
        session = terminal(env)
        await session.start()
        update(phase='replaying_public_prefix', original_agent_timeout=task.config.agent.timeout_sec,
               original_image=task.config.environment.docker_image)
        for sample in spec['prefix']:
            output = await execute(session, sample['commands'])
            with (directory / 'prefix-replay.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(sample_id=sample['sample_id'], output=output)) + '\n')
            update(prefix_batches_replayed=state['prefix_batches_replayed'] + 1,
                   last_prefix_sample=sample['sample_id'])
        before = await session.capture_pane(capture_entire=False)
        (directory / 'public-before.txt').write_text(before)
        reproduced = spec['expected_error'] in before
        update(recorded_public_error_reproduced=reproduced)
        if not reproduced:
            update(phase='prefix_error_not_reproduced', valid_comparison=False)
            return
        update(phase='creating_same_state_branches')
        branches = await env.create_branch_set(2, idle_tmux_session='terminus-2')
        state['same_filesystem_snapshot_verified'] = True
        for index, role in enumerate(['primary', 'proposal']):
            view = AgentBayBranchEnvironmentView(env, branches, index)
            await view.exec('rm -rf /tmp/tmux-*', user='root', timeout_sec=30)
            branch_session = terminal(view)
            await branch_session.start()
            cwd = branches.canonical_shell_state.cwd
            await branch_session.send_keys('cd -- ' + shlex.quote(cwd) + '\n', min_timeout_sec=.5)
            if task_name == 'bn-fit-modify':
                await branch_session.send_keys('source /app/venv/bin/activate\n', min_timeout_sec=.5)
            await env.require_branch_shell_state_equivalent(branches, index, 'terminus-2')
            update(phase=f'executing_{role}', canonical_shell_equivalence=True)
            observed = await execute(branch_session, spec['event'][role]['commands'])
            await env._wait_for_idle_tmux_tree(branches.branch_containers[index], 'terminus-2', timeout_sec=90)
            observed += '\n' + await branch_session.get_incremental_output()
            (directory / f'{role}-candidate-output.txt').write_text(observed)
            probe = await view.exec(spec['public_probe'], user=env.default_user, timeout_sec=90)
            (directory / f'{role}-probe-stdout.txt').write_text(probe.stdout or '')
            (directory / f'{role}-probe-stderr.txt').write_text(probe.stderr or '')
            record = dict(role=role, B=spec['event'][role + '_B'],
                chosen_in_original=spec['event']['accepted'] if role == 'proposal' else not spec['event']['accepted'],
                canonical_shell_equivalence=True, probe_exit_code=probe.return_code,
                original_error_in_probe=spec['expected_error'] in (probe.stdout or '') + (probe.stderr or ''),
                probe_stdout_excerpt=(probe.stdout or '')[-1800:], probe_stderr_excerpt=(probe.stderr or '')[-1800:])
            state['branches'].append(record)
            update()
        update(phase='paired_public_execution_complete', valid_comparison=True,
               immediate_probe_method_better=(state['branches'][1]['probe_exit_code'] == 0
                                             and state['branches'][0]['probe_exit_code'] != 0),
               immediate_probe_method_worse=(state['branches'][0]['probe_exit_code'] == 0
                                            and state['branches'][1]['probe_exit_code'] != 0))

    try:
        await env.start(force_build=False)
        await asyncio.wait_for(replay_and_branch(), timeout=task.config.agent.timeout_sec)
    except Exception as error:
        update(phase='diagnostic_incomplete', valid_comparison=False,
               error=type(error).__name__ + ': ' + str(error)[-1200:])
    finally:
        try:
            await env.stop(delete=True)
            update(cleanup_complete=True, finished_at=stamp())
        except Exception as error:
            update(cleanup_complete=False, cleanup_error=type(error).__name__ + ': ' + str(error)[-600:])


async def main():
    from dotenv import load_dotenv
    from loguru import logger
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        os.environ.pop(key, None)
    logger.remove()
    logger.disable('agentbay')
    logging.basicConfig(level=logging.ERROR)
    protocol = prepare()
    semaphore = asyncio.Semaphore(2)
    async def admitted(spec):
        async with semaphore:
            await run_case(spec)
    save(OUT / 'launch.json', dict(pid=os.getpid(), started_at=stamp(), phase='running', model_calls=0))
    await asyncio.gather(*(admitted(spec) for spec in protocol['cases']))
    results = [json.loads(p.read_text()) for p in OUT.glob('*/result.json')]
    save(OUT / 'summary.json', dict(at=stamp(), cases=results,
        valid_public_pairs=sum(r.get('valid_comparison', False) for r in results),
        method_better=sum(r.get('immediate_probe_method_better', False) for r in results),
        method_worse=sum(r.get('immediate_probe_method_worse', False) for r in results),
        all_cleaned=all(r.get('cleanup_complete') for r in results),
        official_benchmark_gain_claim=False, model_calls=0))
    save(OUT / 'launch.json', dict(pid=os.getpid(), finished_at=stamp(), phase='terminal', model_calls=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(dict(cases=len(prepare()['cases']), model_calls=0)))
    else:
        asyncio.run(main())
